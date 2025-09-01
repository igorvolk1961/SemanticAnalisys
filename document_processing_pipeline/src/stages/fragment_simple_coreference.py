"""
Этап 2: Разрешение кореференций по правилам для простых случаев
"""

import re
import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    CoreferenceResult
)
from .fragment_base import BaseFragmentStage


class FragmentSimpleCoreferenceStage(BaseFragmentStage):
    """Этап простого разрешения кореференций по правилам"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.SIMPLE_COREFERENCE)
        
        # Паттерны для простых кореференций
        self.coreference_patterns = {
            # Местоимения
            "он": ["он", "его", "ему", "им", "нем"],
            "она": ["она", "её", "ей", "ею", "ней"],
            "оно": ["оно", "его", "ему", "им", "нем"],
            "они": ["они", "их", "им", "ими", "них"],
            
            # Указательные местоимения
            "этот": ["этот", "этого", "этому", "этим", "этом"],
            "эта": ["эта", "этой", "эту", "этою"],
            "это": ["это", "этого", "этому", "этим", "этом"],
            "эти": ["эти", "этих", "этим", "этими"],
            
            # Определительные местоимения
            "тот": ["тот", "того", "тому", "тем", "том"],
            "та": ["та", "той", "ту", "тою"],
            "то": ["то", "того", "тому", "тем", "том"],
            "те": ["те", "тех", "тем", "теми"]
        }
        
        # Контекстные слова для определения антецедентов
        self.context_words = [
            "система", "комплекс", "объект", "устройство", "прибор",
            "организация", "учреждение", "предприятие", "компания",
            "документ", "отчет", "план", "программа", "проект",
            "процесс", "метод", "способ", "технология", "решение"
        ]
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Простое разрешение кореференций"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "simple_coreference" in state.stages_to_skip:
            logger.info(f"Пропускаем simple_coreference для фрагмента {state.fragment_id}")
            state.current_stage = self.stage_name
            return state
        
        try:
            # НЕ проверяем кэш - это создает слишком много записей
            # Вместо этого полагаемся на общий результат обработки фрагментов
            
            # Получаем текст для обработки
            text = state.content
            if state.linguistic_analysis and state.linguistic_analysis.tokens:
                # Используем токены из лингвистического анализа
                text = " ".join([token["text"] for token in state.linguistic_analysis.tokens])
            
            # Выполняем разрешение кореференций
            resolved_text, coreference_chains = self._resolve_coreferences(text)
            
            # Вычисляем уверенность
            confidence = self._calculate_confidence(coreference_chains)
            
            # Создаем результат
            result = CoreferenceResult(
                resolved_text=resolved_text,
                coreference_chains=coreference_chains,
                confidence=confidence,
                method="simple_rules"
            )
            
            # Сохраняем результат
            state.simple_coreference = result
            state.current_stage = self.stage_name
            
            # НЕ сохраняем в кэш - это создает слишком много записей
            # Вместо этого сохраняем только общий результат обработки фрагментов
            
            self._log_stage_end(state)
            logger.info(f"Простое разрешение кореференций завершено: {len(coreference_chains)} цепочек")
            
        except Exception as e:
            self._handle_error(state, e)
        
        return state
    
    def _resolve_coreferences(self, text: str) -> tuple[str, list]:
        """Разрешение кореференций по правилам"""
        resolved_text = text
        coreference_chains = []
        
        # Разбиваем текст на предложения
        sentences = re.split(r'[.!?]+', text)
        
        for pronoun, forms in self.coreference_patterns.items():
            for form in forms:
                # Ищем вхождения местоимения
                pattern = r'\b' + re.escape(form) + r'\b'
                matches = list(re.finditer(pattern, text, re.IGNORECASE))
                
                for match in matches:
                    # Ищем антецедент в предыдущих предложениях
                    antecedent = self._find_antecedent(text, match.start(), sentences)
                    
                    if antecedent:
                        # Создаем цепочку кореференций
                        chain = {
                            "pronoun": form,
                            "pronoun_position": match.start(),
                            "antecedent": antecedent["text"],
                            "antecedent_position": antecedent["position"],
                            "confidence": antecedent["confidence"]
                        }
                        coreference_chains.append(chain)
                        
                        # Заменяем местоимение на антецедент
                        resolved_text = (
                            resolved_text[:match.start()] + 
                            antecedent["text"] + 
                            resolved_text[match.end():]
                        )
        
        return resolved_text, coreference_chains
    
    def _find_antecedent(self, text: str, pronoun_pos: int, sentences: list) -> dict:
        """Поиск антецедента для местоимения"""
        # Получаем предложение с местоимением
        current_sentence = ""
        for sentence in sentences:
            if sentence in text[:pronoun_pos]:
                current_sentence = sentence
                break
        
        # Ищем антецедент в предыдущих предложениях
        for sentence in sentences:
            if sentence == current_sentence:
                break
            
            # Ищем контекстные слова в предложении
            for word in self.context_words:
                if word.lower() in sentence.lower():
                    # Вычисляем уверенность на основе расстояния и контекста
                    distance = abs(text.find(sentence) - pronoun_pos)
                    confidence = max(0.1, 1.0 - (distance / len(text)))
                    
                    return {
                        "text": word,
                        "position": text.find(sentence),
                        "confidence": confidence
                    }
        
        return None
    
    def _calculate_confidence(self, coreference_chains: list) -> float:
        """Вычисление общей уверенности в разрешении кореференций"""
        if not coreference_chains:
            return 0.0
        
        total_confidence = sum(chain["confidence"] for chain in coreference_chains)
        return total_confidence / len(coreference_chains)

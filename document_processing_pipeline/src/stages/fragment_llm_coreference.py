"""
Этап 3: Использование LLM для разрешения кореференций в сложных случаях
"""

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


class FragmentLLMCoreferenceStage(BaseFragmentStage):
    """Этап LLM разрешения кореференций для сложных случаев"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.LLM_COREFERENCE)
        self.llm_processor = None
        # Убираем вызов _init_llm_processor() из конструктора
        # Инициализация будет происходить лениво при необходимости
    
    def _init_llm_processor(self):
        """Инициализация LLM процессора"""
        try:
            from processing.llm_batch_processor import LLMBatchProcessor
            self.llm_processor = LLMBatchProcessor()
            logger.info("LLM процессор для кореференций инициализирован")
        except Exception as e:
            logger.error(f"Ошибка инициализации LLM процессора: {e}")
            self.llm_processor = None
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """LLM разрешение кореференций"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "llm_coreference" in state.stages_to_skip:
            logger.info(f"Пропускаем llm_coreference для фрагмента {state.fragment_id}")
            state.current_stage = self.stage_name
            return state
        
        if not self.llm_processor:
            # Ленивая инициализация LLM процессора только при необходимости
            self._init_llm_processor()
            
        if not self.llm_processor:
            self._handle_error(state, Exception("LLM процессор не инициализирован"))
            return state
        
        try:
            # Проверяем конфигурацию отладки
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            
            # Если указан принудительный перезапуск с этого этапа, не используем кэш
            if force_restart_from_stage == "llm_coreference":
                logger.info("Принудительный перезапуск с этапа llm_coreference - игнорируем кэш")
            else:
                # Проверяем кэш только если нет принудительного перезапуска
                cache_key = f"llm_coreference:{state.fragment_id}"
                cached_result = self._load_from_cache(state, cache_key)
                if cached_result:
                    state.llm_coreference = CoreferenceResult(**cached_result)
                    state.current_stage = self.stage_name
                    self._log_stage_end(state)
                    return state
            
            # Получаем текст для обработки
            text = state.content
            if state.simple_coreference:
                # Используем уже разрешенный текст
                text = state.simple_coreference.resolved_text
            
            # Определяем сложные случаи кореференций
            complex_cases = self._identify_complex_cases(text)
            
            if not complex_cases:
                # Нет сложных случаев, используем результат простого разрешения
                if state.simple_coreference:
                    state.llm_coreference = state.simple_coreference
                    state.llm_coreference.method = "simple_rules_only"
                else:
                    # Создаем пустой результат
                    result = CoreferenceResult(
                        resolved_text=text,
                        coreference_chains=[],
                        confidence=1.0,
                        method="no_coreferences"
                    )
                    state.llm_coreference = result
            else:
                # Обрабатываем сложные случаи с помощью LLM
                resolved_text, coreference_chains = await self._resolve_with_llm(text, complex_cases)
                
                # Объединяем с результатами простого разрешения
                if state.simple_coreference:
                    coreference_chains.extend(state.simple_coreference.coreference_chains)
                
                # Вычисляем уверенность
                confidence = self._calculate_llm_confidence(coreference_chains)
                
                # Создаем результат
                result = CoreferenceResult(
                    resolved_text=resolved_text,
                    coreference_chains=coreference_chains,
                    confidence=confidence,
                    method="llm_enhanced"
                )
                state.llm_coreference = result
            
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, state.llm_coreference.dict())
            
            self._log_stage_end(state)
            logger.info(f"LLM разрешение кореференций завершено: {len(state.llm_coreference.coreference_chains)} цепочек")
            
        except Exception as e:
            self._handle_error(state, e)
        
        return state
    
    def _identify_complex_cases(self, text: str) -> list:
        """Идентификация сложных случаев кореференций"""
        complex_cases = []
        
        # Сложные местоимения
        complex_pronouns = [
            "который", "которая", "которое", "которые",
            "чей", "чья", "чьё", "чьи",
            "сам", "сама", "само", "сами",
            "весь", "вся", "всё", "все"
        ]
        
        # Ищем сложные местоимения
        for pronoun in complex_pronouns:
            if pronoun in text.lower():
                complex_cases.append({
                    "type": "complex_pronoun",
                    "pronoun": pronoun,
                    "context": self._get_context(text, pronoun)
                })
        
        # Неоднозначные кореференции
        ambiguous_patterns = [
            r"он\s+[а-я]+\s+он",  # "он ... он"
            r"она\s+[а-я]+\s+она",  # "она ... она"
            r"оно\s+[а-я]+\s+оно",  # "оно ... оно"
        ]
        
        import re
        for pattern in ambiguous_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                complex_cases.append({
                    "type": "ambiguous_reference",
                    "text": match.group(),
                    "position": match.start()
                })
        
        return complex_cases
    
    def _get_context(self, text: str, pronoun: str, context_size: int = 100) -> str:
        """Получение контекста вокруг местоимения"""
        pos = text.lower().find(pronoun.lower())
        if pos == -1:
            return ""
        
        start = max(0, pos - context_size)
        end = min(len(text), pos + len(pronoun) + context_size)
        return text[start:end]
    
    async def _resolve_with_llm(self, text: str, complex_cases: list) -> tuple[str, list]:
        """Разрешение сложных кореференций с помощью LLM"""
        # Создаем промпт для LLM
        prompt = self._create_coreference_prompt(text, complex_cases)
        
        try:
            # Отправляем запрос к LLM
            response = await self.llm_processor.process_batch([prompt])
            
            if response and len(response) > 0:
                # Парсим ответ LLM
                resolved_text, coreference_chains = self._parse_llm_response(response[0])
                return resolved_text, coreference_chains
            else:
                logger.warning("LLM не вернул ответ для разрешения кореференций")
                return text, []
                
        except Exception as e:
            logger.error(f"Ошибка LLM разрешения кореференций: {e}")
            return text, []
    
    def _create_coreference_prompt(self, text: str, complex_cases: list) -> str:
        """Создание промпта для LLM"""
        prompt = f"""
Задача: Разрешить кореференции в тексте.

Текст: {text}

Сложные случаи кореференций:
"""
        
        for i, case in enumerate(complex_cases, 1):
            prompt += f"{i}. {case['type']}: {case.get('pronoun', case.get('text', ''))}\n"
        
        prompt += """
Инструкции:
1. Найдите все местоимения и определите их антецеденты
2. Замените местоимения на соответствующие антецеденты
3. Сохраните смысл и грамматическую корректность текста
4. Верните результат в формате JSON:
{
    "resolved_text": "текст с разрешенными кореференциями",
    "coreference_chains": [
        {
            "pronoun": "местоимение",
            "antecedent": "антецедент",
            "confidence": 0.9
        }
    ]
}
"""
        return prompt
    
    def _parse_llm_response(self, response: str) -> tuple[str, list]:
        """Парсинг ответа LLM"""
        try:
            import json
            # Пытаемся извлечь JSON из ответа
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = response[json_start:json_end]
                data = json.loads(json_str)
                
                resolved_text = data.get("resolved_text", response)
                coreference_chains = data.get("coreference_chains", [])
                
                return resolved_text, coreference_chains
            else:
                # Если JSON не найден, возвращаем исходный текст
                return response, []
                
        except Exception as e:
            logger.error(f"Ошибка парсинга ответа LLM: {e}")
            return response, []
    
    def _calculate_llm_confidence(self, coreference_chains: list) -> float:
        """Вычисление уверенности LLM в разрешении кореференций"""
        if not coreference_chains:
            return 1.0
        
        # Для LLM используем более высокую базовую уверенность
        total_confidence = sum(chain.get("confidence", 0.8) for chain in coreference_chains)
        return min(1.0, total_confidence / len(coreference_chains))

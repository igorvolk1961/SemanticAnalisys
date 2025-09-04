"""
Этап 4: Простое разрешение эллипсисов (тире) по правилам
"""

import re
import sys
from pathlib import Path
from loguru import logger
from typing import List, Dict, Optional, Tuple, Any

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    EllipsisResult
)
from .fragment_base import BaseFragmentStage


class FragmentSimpleEllipsisStage(BaseFragmentStage):
    """Этап простого разрешения эллипсисов (тире) по правилам"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.SIMPLE_ELLIPSIS)
        
        # Паттерны для выявления различных типов тире
        self.patterns = {
            # Тире между подлежащим и сказуемым
            "subject_predicate": re.compile(r'(\w+)\s*—\s*(\w+)', re.IGNORECASE),
            
            # Числовые диапазоны
            "numeric_range": re.compile(r'(\d+(?:\.\d+)?)\s*—\s*(\d+(?:\.\d+)?)'),
            
            # Конструкции "свойство - значение"
            "property_value": re.compile(r'(\w+)\s*—\s*(\d+(?:\.\d+)?\s*\w*)', re.IGNORECASE),
            
            # Перечисления с тире
            "enumeration": re.compile(r':\s*—\s*(\w+)'),
            
            # Географические названия
            "geographic": re.compile(r'([А-Я][а-я]+)\s*—\s*([А-Я][а-я]+)'),
        }
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Обработка фрагмента для выявления эллипсисов"""
        self._log_stage_start(state)
        
        try:
            # Проверяем конфигурацию отладки
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            
            # Если указан принудительный перезапуск с этого этапа, не используем кэш
            if force_restart_from_stage == "simple_ellipsis":
                logger.info("Принудительный перезапуск с этапа simple_ellipsis - игнорируем кэш")
            else:
                # Проверяем кэш только если нет принудительного перезапуска
                cache_key = f"simple_ellipsis:{state.document_id}:{state.global_fragment_number}"
                cached_result = self._load_from_cache(state, cache_key)
                if cached_result:
                    state.simple_ellipsis = EllipsisResult(**cached_result)
                    state.current_stage = self.stage_name
                    self._log_stage_end(state)
                    return state
            
            # Выявляем эллипсисы в тексте
            ellipsis_markers = self._detect_ellipsis_markers(state.content)
            
            # Создаем результат
            result = EllipsisResult(
                resolved_text=state.content,  # Текст остается исходным
                ellipsis_markers=ellipsis_markers,
                method="simple_rules"
            )
            
            # Сохраняем результат
            state.simple_ellipsis = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result)
            
            self._log_stage_end(state)
            return state
            
        except Exception as e:
            self._handle_error(state, e)
            return state
    
    def _detect_ellipsis_markers(self, text: str) -> List[Dict[str, Any]]:
        """Выявление маркеров эллипсисов в тексте"""
        ellipsis_markers = []
        
        # 1. Тире между подлежащим и сказуемым
        subject_predicate_markers = self._detect_subject_predicate_dashes(text)
        ellipsis_markers.extend(subject_predicate_markers)
        
        # 2. Числовые диапазоны
        numeric_range_markers = self._detect_numeric_ranges(text)
        ellipsis_markers.extend(numeric_range_markers)
        
        # 3. Конструкции "свойство - значение"
        property_value_markers = self._detect_property_value_constructs(text)
        ellipsis_markers.extend(property_value_markers)
        
        # 4. Перечисления с тире
        enumeration_markers = self._detect_enumerations(text)
        ellipsis_markers.extend(enumeration_markers)
        
        # 5. Географические названия
        geographic_markers = self._detect_geographic_names(text)
        ellipsis_markers.extend(geographic_markers)
        
        # 6. Тире в неполных предложениях (частично)
        incomplete_sentence_markers = self._detect_incomplete_sentences(text)
        ellipsis_markers.extend(incomplete_sentence_markers)
        
        logger.info(f"Найдено {len(ellipsis_markers)} маркеров эллипсисов")
        return ellipsis_markers
    
    def _detect_subject_predicate_dashes(self, text: str) -> List[Dict[str, Any]]:
        """Выявление тире между подлежащим и сказуемым"""
        markers = []
        matches = self.patterns["subject_predicate"].finditer(text)
        
        for match in matches:
            start_pos = match.start()
            end_pos = match.end()
            subject = match.group(1)
            predicate = match.group(2)
            
            markers.append({
                "type": "subject_predicate",
                "start_pos": start_pos,
                "end_pos": end_pos,
                "text": match.group(0),
                "subject": subject,
                "predicate": predicate,
                "description": f"Тире между подлежащим '{subject}' и сказуемым '{predicate}'"
            })
        
        logger.info(f"Найдено {len(markers)} тире между подлежащим и сказуемым")
        return markers
    
    def _detect_numeric_ranges(self, text: str) -> List[Dict[str, Any]]:
        """Выявление числовых диапазонов"""
        markers = []
        matches = self.patterns["numeric_range"].finditer(text)
        
        for match in matches:
            start_pos = match.start()
            end_pos = match.end()
            start_num = match.group(1)
            end_num = match.group(2)
            
            markers.append({
                "type": "numeric_range",
                "start_pos": start_pos,
                "end_pos": end_pos,
                "text": match.group(0),
                "start_value": float(start_num),
                "end_value": float(end_num),
                "description": f"Числовой диапазон от {start_num} до {end_num}"
            })
        
        logger.info(f"Найдено {len(markers)} числовых диапазонов")
        return markers
    
    def _detect_property_value_constructs(self, text: str) -> List[Dict[str, Any]]:
        """Выявление конструкций 'свойство - значение'"""
        markers = []
        matches = self.patterns["property_value"].finditer(text)
        
        for match in matches:
            start_pos = match.start()
            end_pos = match.end()
            property_name = match.group(1)
            value = match.group(2)
            
            markers.append({
                "type": "property_value",
                "start_pos": start_pos,
                "end_pos": end_pos,
                "text": match.group(0),
                "property": property_name,
                "value": value,
                "description": f"Свойство '{property_name}' равно {value}"
            })
        
        logger.info(f"Найдено {len(markers)} конструкций 'свойство-значение'")
        return markers
    
    def _detect_enumerations(self, text: str) -> List[Dict[str, Any]]:
        """Выявление перечислений с тире"""
        markers = []
        matches = self.patterns["enumeration"].finditer(text)
        
        for match in matches:
            start_pos = match.start()
            end_pos = match.end()
            item = match.group(1)
            
            markers.append({
                "type": "enumeration",
                "start_pos": start_pos,
                "end_pos": end_pos,
                "text": match.group(0),
                "item": item,
                "description": f"Элемент перечисления: {item}"
            })
        
        logger.info(f"Найдено {len(markers)} элементов перечислений")
        return markers
    
    def _detect_geographic_names(self, text: str) -> List[Dict[str, Any]]:
        """Выявление географических названий с тире"""
        markers = []
        matches = self.patterns["geographic"].finditer(text)
        
        for match in matches:
            start_pos = match.start()
            end_pos = match.end()
            name1 = match.group(1)
            name2 = match.group(2)
            
            markers.append({
                "type": "geographic",
                "start_pos": start_pos,
                "end_pos": end_pos,
                "text": match.group(0),
                "name1": name1,
                "name2": name2,
                "description": f"Географическое название: {name1} — {name2}"
            })
        
        logger.info(f"Найдено {len(markers)} географических названий")
        return markers
    
    def _detect_incomplete_sentences(self, text: str) -> List[Dict[str, Any]]:
        """Выявление тире в неполных предложениях (частично)"""
        markers = []
        
        # Ищем тире после союзов "а", "но", "и"
        incomplete_pattern = re.compile(r'\b(а|но|и)\s+(\w+)\s*—\s*(\w+)', re.IGNORECASE)
        matches = incomplete_pattern.finditer(text)
        
        for match in matches:
            start_pos = match.start()
            end_pos = match.end()
            conjunction = match.group(1)
            subject = match.group(2)
            predicate = match.group(3)
            
            markers.append({
                "type": "incomplete_sentence",
                "start_pos": start_pos,
                "end_pos": end_pos,
                "text": match.group(0),
                "conjunction": conjunction,
                "subject": subject,
                "predicate": predicate,
                "description": f"Неполное предложение после союза '{conjunction}': {subject} — {predicate}",
                "confidence": 0.7  # Частичная уверенность
            })
        
        logger.info(f"Найдено {len(markers)} потенциальных неполных предложений")
        return markers

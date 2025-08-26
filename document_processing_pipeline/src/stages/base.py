"""
Базовый класс для этапов обработки
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
from loguru import logger
import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage

# Импортируем модуль парсинга структуры
try:
    from .structure_parser import parse_document_to_dict
    STRUCTURE_PARSER_AVAILABLE = True
    logger.info("Модуль парсинга структуры доступен")
except ImportError as e:
    STRUCTURE_PARSER_AVAILABLE = False
    logger.warning(f"Модуль парсинга структуры недоступен: {e}")


class BaseStage(ABC):
    """Базовый класс для всех этапов обработки"""
    
    def __init__(self, stage_name: str):
        self.stage_name = stage_name
        self._enabled = True
    
    @abstractmethod
    async def process(self, state: DocumentState) -> DocumentState:
        """Обработка состояния документа"""
        pass
    
    def is_enabled(self) -> bool:
        """Проверка, включен ли этап"""
        return self._enabled
    
    def set_enabled(self, enabled: bool):
        """Установка статуса включения этапа"""
        self._enabled = enabled
        logger.info(f"Этап {self.stage_name} {'включен' if enabled else 'отключен'}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Получение статистики этапа"""
        return {
            "name": self.stage_name,
            "enabled": self._enabled
        }


class CacheCheckStage(BaseStage):
    """Этап проверки кэша"""
    
    def __init__(self):
        super().__init__("cache_check")
    
    async def process(self, state: DocumentState) -> DocumentState:
        """Проверка кэша для документа"""
        logger.info(f"🚀 ВХОД в этап cache_check для документа {state.document_id}")
        
        from cache.manager import cache_manager
        
        # Проверяем, работает ли кэш
        if not cache_manager.is_working():
            error_msg = "Кэш недоступен - критическая ошибка"
            logger.exception(error_msg)  # Критическая ошибка
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа cache_check с ошибкой для документа {state.document_id}")
            return state
        
        # Проверяем кэш для каждого этапа
        cached_results = {}
        cache_errors = []
        
        for stage in ["structure_extraction", "linguistic_analysis", "semantic_roles", "llm_processing"]:
            try:
                cached_data = cache_manager.get(state.text, stage)
                if cached_data:
                    cached_results[stage] = cached_data
            except Exception as e:
                error_msg = f"Ошибка получения кэша для этапа {stage}: {e}"
                logger.exception(error_msg)  # Критическая ошибка
                cache_errors.append(error_msg)
        
        # Если есть ошибки кэша - останавливаем выполнение
        if cache_errors:
            error_msg = f"Критические ошибки в кэше: {'; '.join(cache_errors)}"
            logger.exception(error_msg)  # Критическая ошибка
            state.errors.extend(cache_errors)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа cache_check с ошибкой для документа {state.document_id}")
            return state
        
        if cached_results:
            logger.info(f"Найдены кэшированные результаты для {len(cached_results)} этапов")
            state.cached_result = cached_results
        else:
            logger.info("Кэшированные результаты не найдены")
        
        state.processing_stage = ProcessingStage.CACHE_CHECK
        logger.info(f"✅ ВЫХОД из этапа cache_check для документа {state.document_id}")
        return state


class StructureExtractionStage(BaseStage):
    """Этап извлечения структуры документа"""
    
    def __init__(self):
        super().__init__("structure_extraction")
    
    async def process(self, state: DocumentState) -> DocumentState:
        """Извлечение структуры из текста"""
        logger.info(f"🚀 ВХОД в этап structure_extraction для документа {state.document_id}")
        logger.info(f"Извлечение структуры для документа {state.document_id}")
        
        try:
            if STRUCTURE_PARSER_AVAILABLE:
                # Используем реальный парсер структуры
                logger.info("Использую модуль парсинга структуры")
                parsed_structure = parse_document_to_dict(state.text)
                
                # Добавляем метаинформацию
                state.structure = {
                    "type": "document",
                    "parser": "plain_doc_to_json",
                    "sections_count": len(parsed_structure.get("sections", [])),
                    "sections": parsed_structure.get("sections", [])
                }
                
                logger.info(f"Структура успешно извлечена: {len(parsed_structure.get('sections', []))} разделов")
                
            else:
                # Fallback к заглушке если парсер недоступен
                logger.warning("Модуль парсинга недоступен, использую заглушку")
                state.structure = {
                    "type": "document",
                    "parser": "fallback",
                    "sections_count": 1,
                    "sections": [
                        {
                            "section_number": "1",
                            "section_title": "Заголовок",
                            "content": state.text[:100] + "...",
                            "subsection": []
                        }
                    ]
                }
            
            state.processing_stage = ProcessingStage.STRUCTURE_EXTRACTION
            
            # Сохраняем в кэш
            try:
                from cache.manager import cache_manager
                cache_manager.set(state.text, "structure_extraction", state.structure)
                logger.info("Структура успешно сохранена в кэш")
            except Exception as e:
                error_msg = f"Критическая ошибка сохранения структуры в кэш: {e}"
                logger.exception(error_msg)  # Критическая ошибка
                state.errors.append(error_msg)
                state.processing_stage = ProcessingStage.ERROR
                logger.info(f"✅ ВЫХОД из этапа structure_extraction с ошибкой для документа {state.document_id}")
                return state
            
            logger.info(f"✅ ВЫХОД из этапа structure_extraction для документа {state.document_id}")
            return state
            
        except Exception as e:
            error_msg = f"Ошибка извлечения структуры: {e}"
            logger.exception(error_msg)
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа structure_extraction с ошибкой для документа {state.document_id}")
            return state


class LinguisticAnalysisStage(BaseStage):
    """Этап лингвистического анализа (заглушка)"""
    
    def __init__(self):
        super().__init__("linguistic_analysis")
    
    async def process(self, state: DocumentState) -> DocumentState:
        """Лингвистический анализ текста"""
        logger.info(f"🚀 ВХОД в этап linguistic_analysis для документа {state.document_id}")
        logger.info(f"Лингвистический анализ для документа {state.document_id}")
        
        # TODO: Интегрировать slovnet
        state.linguistic_analysis = {
            "tokens": [],
            "morphology": {},
            "syntax": {},
            "entities": []
        }
        
        state.processing_stage = ProcessingStage.LINGUISTIC_ANALYSIS
        
        # Сохраняем в кэш
        try:
            from cache.manager import cache_manager
            cache_manager.set(state.text, "linguistic_analysis", state.linguistic_analysis)
            logger.info("Лингвистический анализ успешно сохранен в кэш")
        except Exception as e:
            error_msg = f"Критическая ошибка сохранения лингвистического анализа в кэш: {e}"
            logger.exception(error_msg)  # Критическая ошибка
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа linguistic_analysis с ошибкой для документа {state.document_id}")
            return state
        
        logger.info(f"✅ ВЫХОД из этапа linguistic_analysis для документа {state.document_id}")
        return state


class SemanticRolesStage(BaseStage):
    """Этап анализа семантических ролей (заглушка)"""
    
    def __init__(self):
        super().__init__("semantic_roles")
    
    async def process(self, state: DocumentState) -> DocumentState:
        """Анализ семантических ролей"""
        logger.info(f"🚀 ВХОД в этап semantic_roles для документа {state.document_id}")
        logger.info(f"Анализ семантических ролей для документа {state.document_id}")
        
        # TODO: Интегрировать srl
        state.semantic_roles = {
            "predicates": [],
            "roles": {},
            "confidence": 0.0
        }
        
        state.processing_stage = ProcessingStage.SEMANTIC_ROLES
        
        # Сохраняем в кэш
        try:
            from cache.manager import cache_manager
            cache_manager.set(state.text, "semantic_roles", state.semantic_roles)
            logger.info("Семантические роли успешно сохранены в кэш")
        except Exception as e:
            error_msg = f"Критическая ошибка сохранения семантических ролей в кэш: {e}"
            logger.exception(error_msg)  # Критическая ошибка
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа semantic_roles с ошибкой для документа {state.document_id}")
            return state
        
        logger.info(f"✅ ВЫХОД из этапа semantic_roles для документа {state.document_id}")
        return state


class LLMProcessingStage(BaseStage):
    """Этап LLM обработки (заглушка)"""
    
    def __init__(self):
        super().__init__("llm_processing")
    
    async def process(self, state: DocumentState) -> DocumentState:
        """LLM обработка документа"""
        logger.info(f"🚀 ВХОД в этап llm_processing для документа {state.document_id}")
        logger.info(f"LLM обработка для документа {state.document_id}")
        
        # TODO: Интегрировать LLM бэкенды
        state.llm_results = {
            "summary": "Краткое содержание документа",
            "keywords": ["ключевое", "слово"],
            "sentiment": "neutral",
            "topics": ["тема1", "тема2"]
        }
        
        state.processing_stage = ProcessingStage.LLM_PROCESSING
        state.is_completed = True
        
        # Сохраняем в кэш
        try:
            from cache.manager import cache_manager
            cache_manager.set(state.text, "llm_processing", state.llm_results)
            logger.info("LLM результаты успешно сохранены в кэш")
        except Exception as e:
            error_msg = f"Критическая ошибка сохранения LLM результатов в кэш: {e}"
            logger.exception(error_msg)  # Критическая ошибка
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа llm_processing с ошибкой для документа {state.document_id}")
            return state
        
        logger.info(f"✅ ВЫХОД из этапа llm_processing для документа {state.document_id}")
        return state 
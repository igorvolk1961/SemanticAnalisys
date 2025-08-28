"""
Базовый класс для этапов обработки
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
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
            
            # Загружаем данные из кэша в соответствующие поля состояния
            if "structure_extraction" in cached_results:
                state.structure = cached_results["structure_extraction"]
                logger.info("Структура загружена из кэша")
            
            if "topic_fragmentation" in cached_results:
                state.topic_fragments = cached_results["topic_fragmentation"]
                logger.info("Тематические фрагменты загружены из кэша")
            
            if "linguistic_analysis" in cached_results:
                state.linguistic_analysis = cached_results["linguistic_analysis"]
                logger.info("Лингвистический анализ загружен из кэша")
            
            if "semantic_roles" in cached_results:
                state.semantic_roles = cached_results["semantic_roles"]
                logger.info("Семантические роли загружены из кэша")
            
            if "llm_processing" in cached_results:
                state.llm_results = cached_results["llm_processing"]
                logger.info("LLM результаты загружены из кэша")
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
        state.needs_llm = True  # Устанавливаем флаг для перехода к LLM обработке
        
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


class TopicFragmentationStage(BaseStage):
    """Этап деления контента на тематические фрагменты"""
    
    def __init__(self):
        super().__init__("topic_fragmentation")
    
    async def process(self, state: DocumentState) -> DocumentState:
        """Деление контента на тематические фрагменты"""
        logger.info(f"🚀 ВХОД в этап topic_fragmentation для документа {state.document_id}")
        logger.info(f"Деление на тематические фрагменты для документа {state.document_id}")
        
        try:
            # Загружаем конфигурацию
            import yaml
            with open("config/topic_fragmentation.yaml", 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # Импортируем необходимые модули
            from processing.fragment_extractor import extract_fragments
            from processing.llm_batch_processor import LLMBatchProcessor
            from backends.base import create_backend
            from config import config as app_config
            
            # Извлекаем фрагменты из структуры документа
            fragments = extract_fragments(state.structure, config)
            texts = [frag.get("content", frag.get("text", "")) for frag in fragments]
            
            if not texts:
                logger.warning("Не найдено текстов для фрагментации")
                state.topic_fragments = {"fragments": []}
            else:
                # Создаем конфигурацию бэкенда
                backend_config = app_config.get_backend_config()
                
                # Создаем конфигурацию приложения для LLM процессора
                llm_app_config = {
                    'prompt_path': config['paths']['prompt'],
                    'examples_path': config['paths']['examples'],
                    'max_retries': 3
                }
                
                # Обрабатываем фрагменты с помощью LLM
                processor = LLMBatchProcessor(backend_config, llm_app_config)
                results = await processor.process_batch(texts)
                
                # Вставляем результаты обратно в структуру документа
                for frag, result in zip(fragments, results):
                    # Вставляем напрямую fragments из результата, минуя reasoning
                    if "fragments" in result:
                        frag["fragments"] = result["fragments"]
                    else:
                        frag["fragments"] = []
                
                # Сохраняем результаты
                state.topic_fragments = {
                    "fragments": results,
                    "total_fragments": len(results),
                    "processing_stats": processor.stats
                }
                
                # Обновляем структуру документа с фрагментами
                state.structure = _update_document_structure(state.structure, fragments)
            
            state.processing_stage = ProcessingStage.TOPIC_FRAGMENTATION
            
            # Сохраняем в кэш
            try:
                from cache.manager import cache_manager
                cache_manager.set(state.text, "topic_fragmentation", state.topic_fragments)
                logger.info("Тематические фрагменты успешно сохранены в кэш")
            except Exception as e:
                logger.warning(f"Не удалось сохранить тематические фрагменты в кэш: {e}")
            
        except Exception as e:
            logger.error(f"Ошибка при делении на тематические фрагменты: {e}")
            state.errors.append(f"Ошибка topic_fragmentation: {str(e)}")
            state.topic_fragments = {"fragments": [], "error": str(e)}
        
        logger.info(f"✅ ВЫХОД из этапа {self.stage_name} для документа {state.document_id}")
        return state


def _update_document_structure(document: Dict[str, Any], fragments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Обновляет структуру документа с результатами фрагментации"""
    # Фрагменты уже обновлены in-place через frag["topic_fragments"] = result
    # Возвращаем обновленную структуру
    return document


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
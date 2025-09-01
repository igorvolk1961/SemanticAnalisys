"""
Этап проверки кэша
"""

import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage
from .base import BaseStage


class CacheCheckStage(BaseStage):
    """Этап проверки кэша"""
    
    def __init__(self):
        super().__init__("cache_check")
    
    async def process(self, state: DocumentState) -> DocumentState:
        """Проверка кэша для документа"""
        logger.info(f"🚀 ВХОД в этап cache_check для документа {state.document_id}")
        
        try:
            # Проверяем конфигурацию отладки
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            
            if force_restart_from_stage:
                logger.info(f"Принудительный перезапуск с этапа: {force_restart_from_stage}")
                state.processing_stage = ProcessingStage.CACHE_CHECK
                logger.info(f"✅ ВЫХОД из этапа cache_check для документа {state.document_id}")
                return state
            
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
            
            for stage in ["structure_extraction", "topic_fragmentation", "structure_enrichment"]:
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
                
                if "structure_enrichment" in cached_results:
                    state.linguistic_analysis = cached_results["structure_enrichment"]
                    logger.info("Лингвистический анализ загружен из кэша")
                

            else:
                logger.info("Кэшированные результаты не найдены")
            
            state.processing_stage = ProcessingStage.CACHE_CHECK
            logger.info(f"✅ ВЫХОД из этапа cache_check для документа {state.document_id}")
            
        except Exception as e:
            error_msg = f"Ошибка проверки кэша: {e}"
            logger.exception(error_msg)
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
        
        return state

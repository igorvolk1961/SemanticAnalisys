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
        
        for stage in ["structure_extraction", "topic_fragmentation", "linguistic_analysis", "semantic_roles", "llm_processing"]:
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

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
        from constants import CACHE_CHECK
        super().__init__(CACHE_CHECK)
    
    async def process(self, state: DocumentState) -> DocumentState:
        """Проверка кэша для документа"""
        logger.info(f"🚀 ВХОД в этап cache_check для документа {state.document_id}")
        
        try:
            # Сначала проверяем работоспособность кэша
            from cache.manager import cache_manager
            if not cache_manager.is_working():
                error_msg = "Кэш недоступен - критическая ошибка"
                logger.exception(error_msg)  # Критическая ошибка
                state.errors.append(error_msg)
                state.processing_stage = ProcessingStage.ERROR
                logger.info(f"✅ ВЫХОД из этапа cache_check с ошибкой для документа {state.document_id}")
                return state
            
            # Проверяем конфигурацию отладки
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            
            if force_restart_from_stage:
                logger.info(f"Принудительный перезапуск с этапа: {force_restart_from_stage}")
                
                # Определяем, какие основные этапы нужно пропустить
                from constants import (
                    STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT,
                    FRAGMENT_STAGES
                )
                main_stages_order = [STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT]
                
                if force_restart_from_stage in main_stages_order:
                    # Если указан основной этап, пропускаем все предыдущие ТОЛЬКО если они уже выполнены
                    start_index = main_stages_order.index(force_restart_from_stage)
                    stages_to_skip = main_stages_order[:start_index]
                    
                    if stages_to_skip:
                        logger.info(f"Проверяем возможность пропуска основных этапов: {', '.join(stages_to_skip)}")
                        
                        stages_actually_skipped = []
                        
                        for stage in stages_to_skip:
                            try:
                                cached_data = cache_manager.get(state.text, stage)
                                if cached_data:
                                    if stage == STRUCTURE_EXTRACTION:
                                        state.structure = cached_data
                                        stages_actually_skipped.append(stage)
                                        logger.info("Структура загружена из кэша (этап можно пропустить)")
                                    elif stage == TOPIC_FRAGMENTATION:
                                        # Извлекаем фрагменты из структуры кэша
                                        if isinstance(cached_data, dict) and 'data' in cached_data:
                                            # Фрагменты находятся в data.sections[].fragments[]
                                            all_fragments = []
                                            sections = cached_data['data'].get('sections', [])
                                            for section in sections:
                                                if isinstance(section, dict) and 'fragments' in section:
                                                    all_fragments.extend(section['fragments'])
                                            state.topic_fragments = all_fragments
                                            logger.info(f"Извлечено {len(all_fragments)} фрагментов из {len(sections)} секций")
                                        else:
                                            state.topic_fragments = cached_data
                                        if state.topic_fragments:
                                            stages_actually_skipped.append(stage)
                                            logger.info(f"Тематические фрагменты загружены из кэша (этап можно пропустить): {len(state.topic_fragments)} фрагментов")
                                        else:
                                            logger.warning("Фрагменты не найдены в кэше - этап не может быть пропущен")
                                    elif stage == STRUCTURE_ENRICHMENT:
                                        state.linguistic_analysis = cached_data
                                        stages_actually_skipped.append(stage)
                                        logger.debug("Лингвистический анализ загружен из кэша (этап можно пропустить)")
                                else:
                                    logger.warning(f"Этап {stage} не может быть пропущен - нет данных в кэше")
                            except Exception as e:
                                logger.warning(f"Не удалось загрузить кэш для этапа {stage}: {e}")
                        
                        # Выходим ТОЛЬКО если ВСЕ предшествующие этапы выполнены
                        if len(stages_actually_skipped) == len(stages_to_skip):
                            logger.info(f"Все предшествующие этапы выполнены и пропущены: {', '.join(stages_actually_skipped)}")
                            state.processing_stage = ProcessingStage.CACHE_CHECK
                            logger.info(f"✅ ВЫХОД из этапа cache_check для документа {state.document_id}")
                            return state
                        else:
                            logger.warning(f"Не все предшествующие этапы выполнены. Выполнено: {len(stages_actually_skipped)}/{len(stages_to_skip)}. Продолжаем выполнение.")
                    else:
                        # Нет этапов для пропуска - выходим
                        logger.info("Нет этапов для пропуска")
                        state.processing_stage = ProcessingStage.CACHE_CHECK
                        logger.info(f"✅ ВЫХОД из этапа cache_check для документа {state.document_id}")
                        return state
                
                elif force_restart_from_stage in FRAGMENT_STAGES:
                    # Если указан этап обработки фрагментов, пропускаем structure_extraction и topic_fragmentation
                    # ТОЛЬКО если они уже выполнены
                    logger.info(f"Проверяем возможность пропуска {STRUCTURE_EXTRACTION} и {TOPIC_FRAGMENTATION} (force_restart_from_stage: {force_restart_from_stage})")
                    
                    stages_actually_skipped = []
                    required_stages = [STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION]
                    
                    for stage in required_stages:
                        try:
                            cached_data = cache_manager.get(state.text, stage)
                            if cached_data:
                                if stage == STRUCTURE_EXTRACTION:
                                    state.structure = cached_data
                                    stages_actually_skipped.append(stage)
                                    logger.info("Структура загружена из кэша (этап можно пропустить)")
                                elif stage == TOPIC_FRAGMENTATION:
                                    # Извлекаем фрагменты из структуры кэша
                                    if isinstance(cached_data, dict) and 'data' in cached_data:
                                        # Фрагменты находятся в data.sections[].fragments[]
                                        all_fragments = []
                                        sections = cached_data['data'].get('sections', [])
                                        for section in sections:
                                            if isinstance(section, dict) and 'fragments' in section:
                                                all_fragments.extend(section['fragments'])
                                        state.topic_fragments = all_fragments
                                        logger.info(f"Извлечено {len(all_fragments)} фрагментов из {len(sections)} секций")
                                    else:
                                        state.topic_fragments = cached_data
                                    if state.topic_fragments:
                                        stages_actually_skipped.append(stage)
                                        logger.info(f"Тематические фрагменты загружены из кэша (этап можно пропустить): {len(state.topic_fragments)} фрагментов")
                                    else:
                                        logger.warning("Фрагменты не найдены в кэше - этап не может быть пропущен")
                            else:
                                logger.warning(f"Этап {stage} не может быть пропущен - нет данных в кэше")
                        except Exception as e:
                            logger.warning(f"Не удалось загрузить кэш для этапа {stage}: {e}")
                    
                    # Выходим ТОЛЬКО если ВСЕ требуемые этапы выполнены
                    if len(stages_actually_skipped) == len(required_stages):
                        logger.info(f"Все требуемые этапы выполнены и пропущены: {', '.join(stages_actually_skipped)}")
                        state.processing_stage = ProcessingStage.CACHE_CHECK
                        logger.info(f"✅ ВЫХОД из этапа cache_check для документа {state.document_id}")
                        return state
                    else:
                        logger.warning(f"Не все требуемые этапы выполнены. Выполнено: {len(stages_actually_skipped)}/{len(required_stages)}. Продолжаем выполнение.")
                
                # Если дошли сюда, значит не все этапы выполнены - продолжаем выполнение
                logger.info("Не все предшествующие этапы выполнены - продолжаем выполнение пайплайна")
            

            
            # Проверяем кэш для каждого этапа
            cached_results = {}
            cache_errors = []
            
            for stage in [STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT]:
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
                if STRUCTURE_EXTRACTION in cached_results:
                    state.structure = cached_results[STRUCTURE_EXTRACTION]
                    logger.info("Структура загружена из кэша")
                
                if TOPIC_FRAGMENTATION in cached_results:
                    # Извлекаем фрагменты из структуры кэша
                    cached_data = cached_results[TOPIC_FRAGMENTATION]
                    if isinstance(cached_data, dict) and 'data' in cached_data:
                        state.topic_fragments = cached_data['data'].get('fragments', [])
                    else:
                        state.topic_fragments = cached_data
                    logger.info(f"Тематические фрагменты загружены из кэша: {len(state.topic_fragments)} фрагментов")
                
                if STRUCTURE_ENRICHMENT in cached_results:
                    state.linguistic_analysis = cached_results[STRUCTURE_ENRICHMENT]
                    logger.debug("Лингвистический анализ загружен из кэша")
                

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

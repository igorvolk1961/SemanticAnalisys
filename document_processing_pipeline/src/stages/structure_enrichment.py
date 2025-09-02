"""
Этап обогащения структуры документа
"""

import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage, FragmentState, FragmentProcessingStage
from .base import BaseStage


class StructureEnrichmentStage(BaseStage):
    """Этап обогащения структуры документа результатами анализа всех фрагментов"""
    
    def __init__(self):
        from constants import STRUCTURE_ENRICHMENT
        super().__init__(STRUCTURE_ENRICHMENT)
    
    async def process_fragment(self, state: FragmentState) -> FragmentState:
        """Обогащение структуры фрагментов"""
        logger.info(f"🚀 ВХОД в этап structure_enrichment для фрагментов {state.fragment_id}")
        logger.info(f"Обогащение структуры фрагмента: {state.topic}")
        
        # TODO: Интегрировать slovnet для анализа фрагментов
        state.structure_enrichment = {
            "tokens": [],
            "morphology": {},
            "syntax": {},
            "entities": [],
            "fragment_topic": state.topic,
            "fragment_content": state.content
        }
        
        # НЕ сохраняем каждый фрагмент в кэш - это создает слишком много записей
        # Вместо этого сохраняем только общий результат обработки фрагментов
        logger.info("Обогащение структуры фрагмента выполнено (без сохранения в кэш)")
        
        state.is_completed = True
        logger.info(f"✅ ВЫХОД из этапа structure_enrichment для фрагмента {state.fragment_id}")
        return state

    async def process(self, state: DocumentState) -> DocumentState:
        """Обогащение структуры документа результатами анализа всех фрагментов"""
        logger.info(f"🚀 ВХОД в этап structure_enrichment для документа {state.document_id}")
        logger.info(f"Обогащение структуры документа результатами анализа всех фрагментов")
        
        # Проверяем, есть ли структура документа
        if not state.structure:
            error_msg = "Структура документа не найдена для лингвистического анализа"
            logger.error(error_msg)
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа structure_enrichment с ошибкой для документа {state.document_id}")
            return state
        
        # Проверяем, есть ли тематические фрагменты
        if hasattr(state, 'topic_fragments') and state.topic_fragments:
            logger.info("Используем фрагменты, загруженные из кэша в cache_check")
            fragments = state.topic_fragments
            logger.info(f"Найдено {len(fragments)} фрагментов, загруженных из кэша")
        else:
            # Если фрагменты не загружены, ищем их в кэше
            from cache.manager import cache_manager
            logger.info("Фрагменты не загружены из кэша, ищем в кэше...")
            
            from constants import TOPIC_FRAGMENTATION
            topic_fragments_cache = cache_manager.get(state.text, TOPIC_FRAGMENTATION)
            if not topic_fragments_cache:
                error_msg = "Тематические фрагменты не найдены в кэше для лингвистического анализа"
                logger.error(error_msg)
                state.errors.append(error_msg)
                state.processing_stage = ProcessingStage.ERROR
                logger.info(f"✅ ВЫХОД из этапа structure_enrichment с ошибкой для документа {state.document_id}")
                return state
            
            # Извлекаем фрагменты из кэша topic_fragmentation
            if isinstance(topic_fragments_cache, dict):
                fragments = topic_fragments_cache.get('fragments', [])
            else:
                fragments = getattr(topic_fragments_cache, 'fragments', [])
            
            if not fragments:
                error_msg = "Массив фрагментов пуст в кэше topic_fragmentation"
                logger.error(error_msg)
                state.errors.append(error_msg)
                state.processing_stage = ProcessingStage.ERROR
                logger.info(f"✅ ВЫХОД из этапа structure_enrichment с ошибкой для документа {state.document_id}")
                return state
            
            logger.info(f"Найдено {len(fragments)} фрагментов в кэше topic_fragmentation")
        
        try:
            # Проверяем конфигурацию отладки
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            debug_fragment_config = debug_config.get("debug_fragment", {})
            
            # Проверяем, нужно ли использовать кэш или запускать обработку заново
            should_use_cache = True
            
            # Если включена отладка конкретного фрагмента, не используем кэш
            if debug_fragment_config.get("enabled", False):
                logger.info("Отладка конкретного фрагмента включена - запускаем обработку заново")
                should_use_cache = False
            elif force_restart_from_stage:
                # Если указан принудительный перезапуск, не используем кэш
                logger.info(f"Принудительный перезапуск с этапа {force_restart_from_stage} - запускаем обработку заново")
                should_use_cache = False
            
            if should_use_cache:
                logger.info("Используем фрагменты из кэша topic_fragmentation")
                
                # Создаем результат обработки фрагментов в нужном формате
                fragment_result = {
                    'fragments': fragments,
                    'total_fragments': len(fragments),
                    'processed_fragments': len(fragments),
                    'failed_fragments': 0,
                    'processing_time': 0.0,
                    'errors': []
                }
            else:
                logger.info("Запускаем обработку фрагментов заново")
                
                # Импортируем процессор фрагментов для повторной обработки
                from pipeline.fragment_processing import fragment_processor
                
                # Запускаем параллельную обработку всех фрагментов
                logger.info("Запуск параллельной обработки фрагментов...")
                fragment_result = await fragment_processor.process_all_fragments(
                    state.structure, 
                    state.document_id,
                    state.text  # Передаем текст документа для правильного поиска в кэше
                )
            
            # Обогащаем структуру документа результатами анализа
            enriched_structure = self._enrich_structure_with_analysis(
                state.structure, 
                fragment_result
            )
            
            # Заменяем структуру на обогащенную
            state.structure = enriched_structure
            
            # Сохраняем результат обработки фрагментов для статистики
            state.fragment_processing_result = fragment_result
            
            # Создаем обобщенную статистику для обратной совместимости
            state.structure_enrichment = self._create_summary_statistics(fragment_result, enriched_structure)
            
            state.processing_stage = FragmentProcessingStage.LINGUISTIC_ANALYSIS
            
            # Сохраняем в кэш только общий результат обработки фрагментов
            from cache.manager import cache_manager
            try:
                from constants import FRAGMENT_PROCESSING
                cache_manager.set(state.text, FRAGMENT_PROCESSING, fragment_result)
                logger.info("Результат обработки фрагментов сохранен в кэш")
            except Exception as e:
                error_msg = f"Ошибка сохранения в кэш: {e}"
                logger.error(error_msg)
                state.errors.append(error_msg)
                # Не прерываем выполнение, так как основная обработка завершена успешно
            
            logger.info(f"✅ ВЫХОД из этапа structure_enrichment для документа {state.document_id}")
            # Безопасно получаем статистику для логирования
            if isinstance(fragment_result, dict):
                processed = fragment_result.get('processed_fragments', 0)
                total = fragment_result.get('total_fragments', 0)
            else:
                processed = fragment_result.processed_fragments
                total = fragment_result.total_fragments
            logger.info(f"Обработано фрагментов: {processed}/{total}")
            
        except Exception as e:
            error_msg = f"Критическая ошибка обогащения структуры документа: {e}"
            logger.exception(error_msg)
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа structure_enrichment с ошибкой для документа {state.document_id}")
            return state
        
        return state
    
    def _enrich_structure_with_analysis(self, structure: dict, fragment_result) -> dict:
        """Обогащает структуру документа результатами анализа всех фрагментов"""
        logger.info("Обогащение структуры документа результатами анализа всех фрагментов...")
        
        # Проверяем тип fragment_result и обрабатываем соответственно
        if isinstance(fragment_result, dict):
            # Если это словарь из кэша
            fragments = fragment_result.get('fragments', [])
            total_fragments = fragment_result.get('total_fragments', 0)
            processed_fragments = fragment_result.get('processed_fragments', 0)
            failed_fragments = fragment_result.get('failed_fragments', 0)
            processing_time = fragment_result.get('processing_time', 0.0)
            errors = fragment_result.get('errors', [])
        else:
            # Если это объект FragmentProcessingResult
            fragments = fragment_result.fragments
            total_fragments = fragment_result.total_fragments
            processed_fragments = fragment_result.processed_fragments
            failed_fragments = fragment_result.failed_fragments
            processing_time = fragment_result.processing_time
            errors = fragment_result.errors
        
        # Создаем словарь для быстрого поиска результатов по fragment_number
        fragment_results = {}
        for fragment in fragments:
            if isinstance(fragment, dict):
                fragment_number = fragment.get('fragment_number')
            else:
                fragment_number = getattr(fragment, 'fragment_number', None)
            
            if fragment_number is not None:
                fragment_results[fragment_number] = fragment
        
        # Рекурсивно обогащаем структуру
        enriched_structure = self._enrich_recursive(structure, fragment_results)
        
        # Добавляем общую статистику на верхний уровень
        enriched_structure["analysis_summary"] = {
            "total_fragments": total_fragments,
            "processed_fragments": processed_fragments,
            "failed_fragments": failed_fragments,
            "processing_time": processing_time,
            "errors": errors
        }
        
        return enriched_structure
    
    def _enrich_recursive(self, data: any, fragment_results: dict) -> any:
        """Рекурсивно обогащает структуру результатами анализа"""
        if isinstance(data, dict):
            enriched = data.copy()
            
            # Если это фрагмент, добавляем результаты анализа
            if "fragment_number" in data and "content" in data:
                fragment_number = data.get('fragment_number', 0)
                
                if fragment_number in fragment_results:
                    fragment_data = fragment_results[fragment_number]
                    
                    # Проверяем тип fragment_data и обрабатываем соответственно
                    if isinstance(fragment_data, dict):
                        # Если это словарь из кэша
                        linguistic_analysis = fragment_data.get('linguistic_analysis', {})
                        simple_coreference = fragment_data.get('simple_coreference', {})
                        ner_spacy = fragment_data.get('ner_spacy', {})
                        current_stage = fragment_data.get('current_stage', {})
                        is_completed = fragment_data.get('is_completed', False)
                        errors = fragment_data.get('errors', [])
                    else:
                        # Если это объект FragmentProcessingState
                        linguistic_analysis = fragment_data.linguistic_analysis
                        simple_coreference = fragment_data.simple_coreference
                        ner_spacy = fragment_data.ner_spacy
                        current_stage = fragment_data.current_stage
                        is_completed = fragment_data.is_completed
                        errors = fragment_data.errors
                    
                    # Добавляем детальные результаты анализа к фрагменту
                    enriched["detailed_analysis"] = {
                        "linguistic_analysis": linguistic_analysis.dict() if hasattr(linguistic_analysis, 'dict') else linguistic_analysis,
                        "simple_coreference": simple_coreference.dict() if hasattr(simple_coreference, 'dict') else simple_coreference,
                        "llm_coreference": fragment_data.get('llm_coreference', None) if isinstance(fragment_data, dict) else (fragment_data.llm_coreference.dict() if fragment_data.llm_coreference else None)
                    }
            
            # Рекурсивно обрабатываем все значения
            for key, value in enriched.items():
                if key not in ["detailed_analysis"]:  # Не обрабатываем уже добавленные поля
                    enriched[key] = self._enrich_recursive(value, fragment_results)
            
            return enriched
            
        elif isinstance(data, list):
            return [self._enrich_recursive(item, fragment_results) for item in data]
        else:
            return data
    
    def _create_summary_statistics(self, fragment_result, enriched_structure: dict) -> dict:
        """Создает обобщенную статистику для обратной совместимости"""
        # Проверяем тип fragment_result и обрабатываем соответственно
        if isinstance(fragment_result, dict):
            # Если это словарь из кэша
            total_fragments = fragment_result.get('total_fragments', 0)
            processed_fragments = fragment_result.get('processed_fragments', 0)
            failed_fragments = fragment_result.get('failed_fragments', 0)
            processing_time = fragment_result.get('processing_time', 0.0)
            errors = fragment_result.get('errors', [])
        else:
            # Если это объект FragmentProcessingResult
            total_fragments = fragment_result.total_fragments
            processed_fragments = fragment_result.processed_fragments
            failed_fragments = fragment_result.failed_fragments
            processing_time = fragment_result.processing_time
            errors = fragment_result.errors
        
        return {
            "total_fragments": total_fragments,
            "processed_fragments": processed_fragments,
            "failed_fragments": failed_fragments,
            "processing_time": processing_time,
            "errors": errors,
            "structure_enriched": True,
            "analysis_summary": enriched_structure.get("analysis_summary", {})
        }
    
    def _count_fragments_in_structure(self, structure: dict) -> int:
        """Подсчитывает общее количество фрагментов в структуре документа"""
        total_count = 0
        
        def count_fragments_recursive(data):
            nonlocal total_count
            if isinstance(data, dict):
                # Если это фрагмент (имеет fragment_number и content)
                if "fragment_number" in data and "content" in data:
                    total_count += 1
                
                # Рекурсивно обрабатываем все значения
                for value in data.values():
                    count_fragments_recursive(value)
            elif isinstance(data, list):
                # Обрабатываем каждый элемент списка
                for item in data:
                    count_fragments_recursive(item)
        
        count_fragments_recursive(structure)
        return total_count

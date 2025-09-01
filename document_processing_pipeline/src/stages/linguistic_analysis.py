"""
Этап лингвистического анализа
"""

import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage, FragmentState
from .base import BaseStage


class LinguisticAnalysisStage(BaseStage):
    """Этап лингвистического анализа (заглушка)"""
    
    def __init__(self):
        super().__init__("linguistic_analysis")
    
    async def process_fragment(self, state: FragmentState) -> FragmentState:
        """Лингвистический анализ фрагмента"""
        logger.info(f"🚀 ВХОД в этап linguistic_analysis для фрагмента {state.fragment_id}")
        logger.info(f"Лингвистический анализ фрагмента: {state.topic}")
        
        # TODO: Интегрировать slovnet для анализа фрагмента
        state.linguistic_analysis = {
            "tokens": [],
            "morphology": {},
            "syntax": {},
            "entities": [],
            "fragment_topic": state.topic,
            "fragment_content": state.content
        }
        
        # Сохраняем в кэш фрагмента
        try:
            from cache.manager import cache_manager
            cache_key = f"{state.document_id}:fragment:{state.fragment_id}:linguistic_analysis"
            cache_manager.set(state.content, "linguistic_analysis", state.linguistic_analysis)
            state.cache_key = cache_key
            logger.info("Лингвистический анализ фрагмента успешно сохранен в кэш")
        except Exception as e:
            error_msg = f"Критическая ошибка сохранения лингвистического анализа фрагмента в кэш: {e}"
            logger.exception(error_msg)
            state.errors.append(error_msg)
            state.is_completed = False
            logger.info(f"✅ ВЫХОД из этапа linguistic_analysis с ошибкой для фрагмента {state.fragment_id}")
            return state
        
        state.is_completed = True
        logger.info(f"✅ ВЫХОД из этапа linguistic_analysis для фрагмента {state.fragment_id}")
        return state

    async def process(self, state: DocumentState) -> DocumentState:
        """Лингвистический анализ текста - обогащает структуру документа результатами анализа"""
        logger.info(f"🚀 ВХОД в этап linguistic_analysis для документа {state.document_id}")
        logger.info(f"Обогащение структуры документа результатами анализа")
        
        # Проверяем, есть ли структура с фрагментами
        if not state.structure:
            error_msg = "Структура документа не найдена для лингвистического анализа"
            logger.error(error_msg)
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа linguistic_analysis с ошибкой для документа {state.document_id}")
            return state
        
        try:
            # Импортируем процессор фрагментов
            from pipeline.fragment_processing import fragment_processor
            
            # Запускаем параллельную обработку всех фрагментов
            logger.info("Запуск параллельной обработки фрагментов...")
            fragment_result = await fragment_processor.process_all_fragments(
                state.structure, 
                state.document_id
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
            state.linguistic_analysis = self._create_summary_statistics(fragment_result, enriched_structure)
            
            state.processing_stage = ProcessingStage.LINGUISTIC_ANALYSIS
            
            # Сохраняем в кэш
            from cache.manager import cache_manager
            cache_manager.set(state.text, "linguistic_analysis", state.linguistic_analysis)
            logger.info("Лингвистический анализ (обогащенная структура) успешно сохранен в кэш")
            
            logger.info(f"✅ ВЫХОД из этапа linguistic_analysis для документа {state.document_id}")
            logger.info(f"Обработано фрагментов: {fragment_result.processed_fragments}/{fragment_result.total_fragments}")
            
        except Exception as e:
            error_msg = f"Критическая ошибка обогащения структуры документа: {e}"
            logger.exception(error_msg)
            state.errors.append(error_msg)
            state.processing_stage = ProcessingStage.ERROR
            logger.info(f"✅ ВЫХОД из этапа linguistic_analysis с ошибкой для документа {state.document_id}")
            return state
        
        return state
    
    def _enrich_structure_with_analysis(self, structure: dict, fragment_result) -> dict:
        """Обогащает структуру документа результатами анализа фрагментов"""
        logger.info("Обогащение структуры документа результатами анализа...")
        
        # Создаем словарь для быстрого поиска результатов по fragment_number
        fragment_results = {}
        for fragment in fragment_result.fragments:
            if hasattr(fragment, 'fragment_number'):
                fragment_results[fragment.fragment_number] = fragment
        
        # Рекурсивно обогащаем структуру
        enriched_structure = self._enrich_recursive(structure, fragment_results)
        
        # Добавляем общую статистику на верхний уровень
        enriched_structure["analysis_summary"] = {
            "total_fragments": fragment_result.total_fragments,
            "processed_fragments": fragment_result.processed_fragments,
            "failed_fragments": fragment_result.failed_fragments,
            "processing_time": fragment_result.processing_time,
            "errors": fragment_result.errors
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
                    
                    # Добавляем результаты анализа к фрагменту
                    enriched["linguistic_analysis"] = {
                        "tokens_count": fragment_data.linguistic_analysis.token_count if fragment_data.linguistic_analysis else 0,
                        "sentences_count": fragment_data.linguistic_analysis.sentence_count if fragment_data.linguistic_analysis else 0,
                        "entities_count": len(fragment_data.ner_spacy.entities) if fragment_data.ner_spacy else 0,
                        "coreference_chains": len(fragment_data.simple_coreference.coreference_chains) if fragment_data.simple_coreference else 0,
                        "processing_stage": fragment_data.current_stage.value if fragment_data.current_stage else "unknown",
                        "is_completed": fragment_data.is_completed,
                        "errors": fragment_data.errors,
                        "pos_distribution": fragment_data.linguistic_analysis.pos_distribution if fragment_data.linguistic_analysis else {},
                        "lemma_count": fragment_data.linguistic_analysis.lemma_count if fragment_data.linguistic_analysis else 0
                    }
                    
                    # Добавляем детальные результаты (если нужны)
                    enriched["detailed_analysis"] = {
                        "linguistic_analysis": fragment_data.linguistic_analysis.dict() if fragment_data.linguistic_analysis else None,
                        "simple_coreference": fragment_data.simple_coreference.dict() if fragment_data.simple_coreference else None,
                        "llm_coreference": fragment_data.llm_coreference.dict() if fragment_data.llm_coreference else None
                    }
            
            # Рекурсивно обрабатываем все значения
            for key, value in enriched.items():
                if key not in ["linguistic_analysis", "detailed_analysis"]:  # Не обрабатываем уже добавленные поля
                    enriched[key] = self._enrich_recursive(value, fragment_results)
            
            return enriched
            
        elif isinstance(data, list):
            return [self._enrich_recursive(item, fragment_results) for item in data]
        else:
            return data
    
    def _create_summary_statistics(self, fragment_result, enriched_structure: dict) -> dict:
        """Создает обобщенную статистику для обратной совместимости"""
        return {
            "total_fragments": fragment_result.total_fragments,
            "processed_fragments": fragment_result.processed_fragments,
            "failed_fragments": fragment_result.failed_fragments,
            "processing_time": fragment_result.processing_time,
            "errors": fragment_result.errors,
            "structure_enriched": True,
            "analysis_summary": enriched_structure.get("analysis_summary", {})
        }

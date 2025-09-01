"""
Этап LLM обработки
"""

import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage, FragmentState
from .base import BaseStage


class LLMProcessingStage(BaseStage):
    """Этап LLM обработки (заглушка)"""
    
    def __init__(self):
        super().__init__("llm_processing")
    
    async def process_fragment(self, state: FragmentState) -> FragmentState:
        """LLM обработка фрагмента"""
        logger.info(f"🚀 ВХОД в этап llm_processing для фрагмента {state.fragment_id}")
        logger.info(f"LLM обработка фрагмента: {state.topic}")
        
        # TODO: Интегрировать LLM бэкенды для анализа фрагмента
        state.llm_results = {
            "summary": f"Краткое содержание фрагмента: {state.topic}",
            "keywords": ["ключевое", "слово"],
            "sentiment": "neutral",
            "topics": [state.topic],
            "fragment_topic": state.topic,
            "fragment_content": state.content
        }
        
        # Сохраняем в кэш фрагмента
        try:
            from cache.manager import cache_manager
            cache_key = f"{state.document_id}:fragment:{state.fragment_id}:llm_processing"
            cache_manager.set(state.content, "llm_processing", state.llm_results)
            state.cache_key = cache_key
            logger.info("LLM результаты фрагмента успешно сохранены в кэш")
        except Exception as e:
            error_msg = f"Критическая ошибка сохранения LLM результатов фрагмента в кэш: {e}"
            logger.exception(error_msg)
            state.errors.append(error_msg)
            state.is_completed = False
            logger.info(f"✅ ВЫХОД из этапа llm_processing с ошибкой для фрагмента {state.fragment_id}")
            return state
        
        state.is_completed = True
        logger.info(f"✅ ВЫХОД из этапа llm_processing для фрагмента {state.fragment_id}")
        return state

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

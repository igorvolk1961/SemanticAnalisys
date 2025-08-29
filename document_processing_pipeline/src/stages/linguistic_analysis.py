"""
Этап лингвистического анализа
"""

import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage
from .base import BaseStage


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

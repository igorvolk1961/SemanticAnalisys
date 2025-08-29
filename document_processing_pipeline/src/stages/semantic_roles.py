"""
Этап анализа семантических ролей
"""

import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage
from .base import BaseStage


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

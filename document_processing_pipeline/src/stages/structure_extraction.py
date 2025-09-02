"""
Этап извлечения структуры документа
"""

import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage
from .base import BaseStage

# Импортируем модуль парсинга структуры
try:
    from processing.structure_parser import parse_document_to_dict
    STRUCTURE_PARSER_AVAILABLE = True
    logger.info("Модуль парсинга структуры доступен")
except ImportError as e:
    STRUCTURE_PARSER_AVAILABLE = False
    logger.warning(f"Модуль парсинга структуры недоступен: {e}")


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
                from constants import STRUCTURE_EXTRACTION
                cache_manager.set(state.text, STRUCTURE_EXTRACTION, state.structure)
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

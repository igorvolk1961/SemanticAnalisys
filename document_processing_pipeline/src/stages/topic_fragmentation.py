"""
Этап фрагментации по темам
"""

import sys
from pathlib import Path
from typing import Dict, Any, List
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage
from .base import BaseStage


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
            from processing.fragment_parent_extractor import extract_fragment_parents
            from processing.llm_batch_processor import LLMBatchProcessor
            from config import config as app_config
            
            # Извлекаем фрагменты из структуры документа
            fragment_parents = extract_fragment_parents(state.structure, config)
            texts = [parent.get("content", parent.get("text", "")) for parent in fragment_parents]
            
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
                for parent, result in zip(fragment_parents, results):
                    # Вставляем напрямую fragments из результата, минуя reasoning
                    if "fragments" in result:
                        parent["fragments"] = result["fragments"]
                    else:
                        parent["fragments"] = []
                
                # Сохраняем результаты
                state.topic_fragments = {
                    "fragments": results,
                    "total_fragments": len(results),
                    "processing_stats": processor.stats
                }
                
                # Обновляем структуру документа с фрагментами
                state.structure = _update_document_structure(state.structure, fragment_parents)
            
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

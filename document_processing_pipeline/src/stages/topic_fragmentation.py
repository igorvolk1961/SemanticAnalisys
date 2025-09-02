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
        from constants import TOPIC_FRAGMENTATION
        super().__init__(TOPIC_FRAGMENTATION)
    
    async def process(self, state: DocumentState) -> DocumentState:
        """Деление контента на тематические фрагменты"""
        logger.info(f"🚀 ВХОД в этап topic_fragmentation для документа {state.document_id}")
        logger.info(f"Деление на тематические фрагменты для документа {state.document_id}")
        
        try:
            # Проверяем конфигурацию отладки
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            
            # Если указан принудительный перезапуск с этого этапа, не используем кэш
            from constants import TOPIC_FRAGMENTATION
            if force_restart_from_stage == TOPIC_FRAGMENTATION:
                logger.info("Принудительный перезапуск с этапа topic_fragmentation - игнорируем кэш")
            else:
                # Проверяем кэш только если нет принудительного перезапуска
                try:
                    from cache.manager import cache_manager
                    cached_result = cache_manager.get(state.text, TOPIC_FRAGMENTATION)
                    if cached_result:
                        logger.info("✅ Найдены тематические фрагменты в кэше")
                        state.topic_fragments = cached_result
                        
                        # Обновляем структуру документа фрагментами из кэша
                        if "fragments" in cached_result:
                            from processing.fragment_parent_extractor import extract_fragment_parents
                            import yaml
                            with open("config/topic_fragmentation.yaml", 'r', encoding='utf-8') as f:
                                config = yaml.safe_load(f)
                            fragment_parents = extract_fragment_parents(state.structure, config)
                            
                            # Обновляем структуру фрагментами из кэша
                            for i, (parent, fragment_data) in enumerate(zip(fragment_parents, cached_result["fragments"])):
                                if "fragments" in fragment_data:
                                    parent["fragments"] = fragment_data["fragments"]
                                else:
                                    parent["fragments"] = []
                            
                            logger.info(f"Структура документа обновлена фрагментами из кэша: {len(cached_result['fragments'])} фрагментов")
                        
                        state.processing_stage = ProcessingStage.TOPIC_FRAGMENTATION
                        logger.info(f"✅ ВЫХОД из этапа {self.stage_name} для документа {state.document_id} (из кэша)")
                        return state
                except Exception as e:
                    logger.warning(f"Не удалось проверить кэш: {e}")
            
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
                
                # Обрабатываем фрагменты по одному, чтобы сохранить результаты успешных
                results = []
                successful_count = 0
                failed_count = 0
                
                for i, (text, parent) in enumerate(zip(texts, fragment_parents)):
                    try:
                        logger.info(f"Обработка раздела {i+1}/{len(texts)}: {parent.get('section_title', f'Раздел {i+1}')}")
                        
                        # Обрабатываем один раздел
                        processor = LLMBatchProcessor(backend_config, llm_app_config)
                        single_result = await processor.process_batch([text])
                        
                        if single_result and len(single_result) > 0:
                            result = single_result[0]
                            if not result.get('error'):
                                # Успешная обработка
                                results.append(result)
                                successful_count += 1
                                
                                # Вставляем результат в структуру документа
                                if "fragments" in result:
                                    parent["fragments"] = result["fragments"]
                                else:
                                    parent["fragments"] = []
                                
                                logger.info(f"✅ Раздел {i+1} успешно обработан")
                            else:
                                # Ошибка обработки конкретного раздела
                                logger.error(f"❌ Ошибка обработки раздела {i+1}: {result.get('error')}")
                                results.append({"error": result.get('error'), "fragments": []})
                                failed_count += 1
                        else:
                            logger.error(f"❌ Пустой результат для раздела {i+1}")
                            results.append({"error": "Пустой результат", "fragments": []})
                            failed_count += 1
                            
                    except Exception as e:
                        logger.error(f"❌ Критическая ошибка обработки раздела {i+1}: {e}")
                        results.append({"error": str(e), "fragments": []})
                        failed_count += 1
                        # Продолжаем обработку следующих разделов
                        continue
                
                # Сохраняем результаты
                state.topic_fragments = {
                    "fragments": results,
                    "total_fragments": len(results),
                    "successful_fragments": successful_count,
                    "failed_fragments": failed_count,
                    "success_rate": successful_count / len(results) if results else 0.0
                }
                
                # Обновляем структуру документа с фрагментами
                state.structure = _update_document_structure(state.structure, fragment_parents)
                
                logger.info(f"Обработка завершена: {successful_count} успешно, {failed_count} с ошибками")
            
            state.processing_stage = ProcessingStage.TOPIC_FRAGMENTATION
            
            # Сохраняем в кэш
            try:
                from cache.manager import cache_manager
                logger.info(f"Сохраняем в кэш с ключом: text='{state.text[:100]}...', stage='topic_fragmentation'")
                logger.info(f"Document ID: {state.document_id}")
                cache_manager.set(state.text, TOPIC_FRAGMENTATION, state.topic_fragments)
                logger.info("Тематические фрагменты успешно сохранены в кэш")
            except Exception as e:
                logger.warning(f"Не удалось сохранить тематические фрагменты в кэш: {e}")
            
        except Exception as e:
            logger.error(f"Критическая ошибка при делении на тематические фрагменты: {e}")
            state.errors.append(f"Ошибка topic_fragmentation: {str(e)}")
            state.topic_fragments = {"fragments": [], "error": str(e)}
        
        logger.info(f"✅ ВЫХОД из этапа {self.stage_name} для документа {state.document_id}")
        return state


def _update_document_structure(document: Dict[str, Any], fragments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Обновляет структуру документа с результатами фрагментации"""
    # Фрагменты уже обновлены in-place через frag["topic_fragments"] = result
    # Возвращаем обновленную структуру
    return document

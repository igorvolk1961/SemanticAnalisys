"""
LangGraph пайплайн для обработки документов
"""

import uuid
from typing import Dict, Any
from loguru import logger

from langgraph.graph import StateGraph, END
# Убираем MemorySaver - он требует сложной конфигурации
# from langgraph.checkpoint.memory import MemorySaver

import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage
from stages.cache_check import CacheCheckStage
from stages.structure_extraction import StructureExtractionStage
from stages.topic_fragmentation import TopicFragmentationStage
from stages.structure_enrichment import StructureEnrichmentStage

from config import config
from constants import (
    CACHE_CHECK, STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT
)


class DocumentProcessingPipeline:
    """Пайплайн обработки документов на LangGraph"""
    
    def __init__(self):
        self.graph = None
        self.stages = {}
        self._init_stages()
        self._build_graph()
    
    def _init_stages(self):
        """Инициализация этапов обработки"""
        self.stages = {
            "cache_check": CacheCheckStage(),
            "structure_extraction": StructureExtractionStage(),
            "topic_fragmentation": TopicFragmentationStage(),
            "structure_enrichment": StructureEnrichmentStage()
        }
        
        # Настройка этапов из конфигурации
        pipeline_config = config.get_pipeline_config()
        for stage_name, enabled in pipeline_config.stages.items():
            if stage_name in self.stages:
                self.stages[stage_name].set_enabled(enabled)
    
    def _build_graph(self):
        """Построение графа обработки"""
        logger.info("Построение графа обработки документов...")
        
        # Создание графа
        self.graph = StateGraph(dict)
        
        # Добавление узлов
        for stage_name, stage in self.stages.items():
            if stage.is_enabled():
                # Создаем обертку для преобразования между dict и DocumentState
                def create_wrapper(stage_obj):
                    async def wrapper(state_dict):
                        # Преобразуем словарь в DocumentState
                        state = DocumentState(**state_dict)
                        # Вызываем оригинальный метод
                        result = await stage_obj.process(state)
                        # Преобразуем результат обратно в словарь
                        return result.model_dump()
                    return wrapper
                
                self.graph.add_node(stage_name, create_wrapper(stage))
                logger.info(f"Добавлен узел: {stage_name}")
        
        # Добавление связей
        self._add_edges()
        
        # Компиляция графа
        self.graph = self.graph.compile()
        
        logger.info("Граф обработки документов построен")
    
    def _add_edges(self):
        """Добавление связей между узлами"""
        
        from constants import (
            CACHE_CHECK, STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT
        )
        
        # Определяем первый узел для entrypoint
        first_node = None
        for stage_name in [CACHE_CHECK, STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT]:
            if stage_name in self.stages and self.stages[stage_name].is_enabled():
                first_node = stage_name
                break
        
        if not first_node:
            logger.warning("Нет активных этапов для обработки")
            return
        
        # Устанавливаем entrypoint
        self.graph.set_entry_point(first_node)
        logger.info(f"Установлен entrypoint: {first_node}")
        
        # Условные переходы после cache_check
        if CACHE_CHECK in self.stages and self.stages[CACHE_CHECK].is_enabled():
            # Создаем словарь переходов только для включенных этапов
            cache_check_edges = {"end": END}
            
            if STRUCTURE_EXTRACTION in self.stages and self.stages[STRUCTURE_EXTRACTION].is_enabled():
                cache_check_edges[STRUCTURE_EXTRACTION] = STRUCTURE_EXTRACTION
            if TOPIC_FRAGMENTATION in self.stages and self.stages[TOPIC_FRAGMENTATION].is_enabled():
                cache_check_edges[TOPIC_FRAGMENTATION] = TOPIC_FRAGMENTATION
            if STRUCTURE_ENRICHMENT in self.stages and self.stages[STRUCTURE_ENRICHMENT].is_enabled():
                cache_check_edges[STRUCTURE_ENRICHMENT] = STRUCTURE_ENRICHMENT

            
            self.graph.add_conditional_edges(
                CACHE_CHECK,
                self._should_run_structure_extraction,
                cache_check_edges
            )
            enabled_stages = [k for k in cache_check_edges.keys() if k != "end"]
            logger.info(f"Добавлена условная связь: {CACHE_CHECK} -> ({' | '.join(enabled_stages)} | end)")
            
            # Добавляем переходы ТОЛЬКО между этапами, которые могут выполняться после cache_check
            if STRUCTURE_EXTRACTION in self.stages and self.stages[STRUCTURE_EXTRACTION].is_enabled():
                # structure_extraction -> следующий включенный этап
                next_stage = self._get_next_enabled_stage(TOPIC_FRAGMENTATION)
                if next_stage:
                    self.graph.add_edge(STRUCTURE_EXTRACTION, next_stage)
                    logger.info(f"Добавлена связь: {STRUCTURE_EXTRACTION} -> {next_stage}")
                else:
                    self.graph.add_edge(STRUCTURE_EXTRACTION, END)
                    logger.info(f"Добавлена связь: {STRUCTURE_EXTRACTION} -> end")
            
            if TOPIC_FRAGMENTATION in self.stages and self.stages[TOPIC_FRAGMENTATION].is_enabled():
                # Создаем словарь переходов только для включенных этапов
                topic_fragmentation_edges = {"end": END}
                
                if STRUCTURE_ENRICHMENT in self.stages and self.stages[STRUCTURE_ENRICHMENT].is_enabled():
                    topic_fragmentation_edges[STRUCTURE_ENRICHMENT] = STRUCTURE_ENRICHMENT

                
                self.graph.add_conditional_edges(
                    TOPIC_FRAGMENTATION,
                    self._should_run_structure_enrichment,
                    topic_fragmentation_edges
                )
                enabled_stages = [k for k in topic_fragmentation_edges.keys() if k != "end"]
                logger.info(f"Добавлена условная связь: {TOPIC_FRAGMENTATION} -> ({' | '.join(enabled_stages)} | end)")
            
            if STRUCTURE_ENRICHMENT in self.stages and self.stages[STRUCTURE_ENRICHMENT].is_enabled():
                # structure_enrichment -> конец пайплайна
                self.graph.add_edge(STRUCTURE_ENRICHMENT, END)
                logger.info(f"Добавлена связь: {STRUCTURE_ENRICHMENT} -> end")
            

        else:
            # Если cache_check отключен, добавляем обычные связи
            if STRUCTURE_EXTRACTION in self.stages and self.stages[STRUCTURE_EXTRACTION].is_enabled():
                self.graph.add_edge(STRUCTURE_EXTRACTION, STRUCTURE_ENRICHMENT)
                logger.info(f"Добавлена связь: {STRUCTURE_EXTRACTION} -> {STRUCTURE_ENRICHMENT}")
            
            if STRUCTURE_ENRICHMENT in self.stages and self.stages[STRUCTURE_ENRICHMENT].is_enabled():
                self.graph.add_edge(STRUCTURE_ENRICHMENT, END)
                logger.info(f"Добавлена связь: {STRUCTURE_ENRICHMENT} -> end")
        
        logger.info("Все связи между узлами добавлены")
    
    def _get_next_enabled_stage(self, start_stage: str) -> str:
        """Находит следующий включенный этап после указанного"""
        from constants import TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT
        stage_order = [TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT]
        
        try:
            start_index = stage_order.index(start_stage)
            for stage in stage_order[start_index:]:
                if stage in self.stages and self.stages[stage].is_enabled():
                    return stage
        except ValueError:
            pass
        
        return None
    
    def _should_run_structure_extraction(self, state: dict) -> str:
        """Определяет следующий этап после cache_check на основе уже загруженных данных"""
        logger.info(f"🔍 УСЛОВНАЯ ФУНКЦИЯ cache_check вызвана. Этап: {state.get('processing_stage')}")
        logger.info(f"  Структура: {bool(state.get('structure'))}, тематические фрагменты: {bool(state.get('topic_fragments'))}")
        
        # Проверяем force_restart_from_stage
        from config import ConfigManager
        config_manager = ConfigManager()
        config = config_manager.get_config()
        debug_config = config.get("debug", {})
        force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
        
        if force_restart_from_stage:
            from constants import (
                STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT,
                FRAGMENT_STAGES
            )
            main_stages_order = [STRUCTURE_EXTRACTION, TOPIC_FRAGMENTATION, STRUCTURE_ENRICHMENT]
            
            if force_restart_from_stage in main_stages_order:
                start_index = main_stages_order.index(force_restart_from_stage)
                stages_to_skip = main_stages_order[:start_index]
                
                if STRUCTURE_EXTRACTION in stages_to_skip:
                    logger.info(f"Пропускаем {STRUCTURE_EXTRACTION} (force_restart_from_stage: {force_restart_from_stage})")
                    if TOPIC_FRAGMENTATION in stages_to_skip:
                        logger.info(f"Пропускаем {TOPIC_FRAGMENTATION} (force_restart_from_stage: {force_restart_from_stage})")
                        return STRUCTURE_ENRICHMENT if STRUCTURE_ENRICHMENT in self.stages and self.stages[STRUCTURE_ENRICHMENT].is_enabled() else "end"
                    else:
                        return TOPIC_FRAGMENTATION if TOPIC_FRAGMENTATION in self.stages and self.stages[TOPIC_FRAGMENTATION].is_enabled() else "end"
            
            elif force_restart_from_stage in FRAGMENT_STAGES:
                # Если указан этап обработки фрагментов, проверяем, можно ли пропустить предыдущие этапы
                logger.info(f"Проверяем возможность пропуска {STRUCTURE_EXTRACTION} и {TOPIC_FRAGMENTATION} (force_restart_from_stage: {force_restart_from_stage})")
                
                # Пропускаем этапы ТОЛЬКО если они уже выполнены и загружены в state
                if state.get('structure') and state.get('topic_fragments'):
                    logger.info(f"Предыдущие этапы выполнены, пропускаем {STRUCTURE_EXTRACTION} и {TOPIC_FRAGMENTATION}")
                    return STRUCTURE_ENRICHMENT if STRUCTURE_ENRICHMENT in self.stages and self.stages[STRUCTURE_ENRICHMENT].is_enabled() else "end"
                else:
                    logger.info(f"Предыдущие этапы не выполнены, начинаем с {STRUCTURE_EXTRACTION}")
                    return STRUCTURE_EXTRACTION
        
        # Если структура есть в кэше, пропускаем structure_extraction
        if state.get('structure'):
            logger.info("Структура найдена в кэше, пропускаем structure_extraction")
            
            # Если тематические фрагменты тоже есть в кэше, пропускаем и их
            if state.get('topic_fragments'):
                logger.info("Тематические фрагменты тоже найдены в кэше, пропускаем topic_fragmentation")
                return self._get_next_enabled_stage(STRUCTURE_ENRICHMENT) or "end"
            else:
                logger.info("Тематические фрагменты не найдены, переход к topic_fragmentation")
                return TOPIC_FRAGMENTATION
        else:
            logger.info("Структура не найдена, переход к structure_extraction")
            return STRUCTURE_EXTRACTION

    def _should_run_topic_fragmentation(self, state: dict) -> str:
        """Определяет следующий этап после topic_fragmentation на основе уже загруженных данных"""
        logger.info(f"🔍 УСЛОВНАЯ ФУНКЦИЯ topic_fragmentation вызвана. Этап: {state.get('processing_stage')}")
        logger.info(f"  Тематические фрагменты: {bool(state.get('topic_fragments'))}")
        
        # Проверяем, есть ли ошибки в topic_fragmentation
        topic_fragmentation_errors = [e for e in state.get('errors', []) if "topic_fragmentation" in e.lower()]
        if topic_fragmentation_errors:
            logger.warning(f"Обнаружены ошибки в topic_fragmentation: {topic_fragmentation_errors}")
            logger.info("Продолжаем выполнение пайплайна несмотря на ошибки topic_fragmentation")
        
        # Простая логика: если тематические фрагменты есть в кэше, пропускаем topic_fragmentation
        if state.topic_fragments:
            logger.info("Тематические фрагменты найдены в кэше, пропускаем topic_fragmentation")
            return self._get_next_enabled_stage(STRUCTURE_ENRICHMENT) or "end"
        else:
            logger.info("Тематические фрагменты не найдены, переход к topic_fragmentation")
            return TOPIC_FRAGMENTATION

    def _should_run_structure_enrichment(self, state: dict) -> str:
        """Определяет следующий этап после structure_enrichment на основе уже загруженных данных"""
        logger.info(f"🔍 УСЛОВНАЯ ФУНКЦИЯ structure_enrichment вызвана. Этап: {state.get('processing_stage')}")
        logger.info(f"  Обогащение структуры: {bool(state.get('structure_enrichment_result'))}")
        
        # Проверяем, есть ли ошибки в предыдущих этапах
        if state.get('errors'):
            logger.warning(f"Обнаружены ошибки в предыдущих этапах: {state.get('errors')}")
            logger.info("Продолжаем выполнение пайплайна несмотря на ошибки")
        
        # Простая логика: если обогащение структуры есть в кэше, пропускаем structure_enrichment
        if state.get('structure_enrichment_result'):
            logger.info("Обогащение структуры найдено в кэше, пропускаем structure_enrichment")
            return "end"
        else:
            logger.info("Обогащение структуры не найдено, переход к structure_enrichment")
            return STRUCTURE_ENRICHMENT
    
    async def process_document(self, text: str, document_id: str = None) -> DocumentState:
        """Обработка документа"""
        if not document_id:
            document_id = str(uuid.uuid4())
        
        # Создание начального состояния
        initial_state = {
            "document_id": document_id,
            "text": text,
            "processing_stage": ProcessingStage.STARTED
        }
        
        logger.info(f"Начало обработки документа {document_id}")
        logger.info(f"Активные этапы: {[name for name, stage in self.stages.items() if stage.is_enabled()]}")
        logger.info(f"Граф создан: {self.graph is not None}")
        
        try:
            # Запуск пайплайна
            logger.info("Запуск графа обработки...")
            result = await self.graph.ainvoke(initial_state)
            logger.info(f"Граф завершил выполнение. Тип результата: {type(result)}")
            
            # LangGraph возвращает словарь, нужно преобразовать обратно в DocumentState
            if isinstance(result, dict):
                logger.info(f"Результат - словарь. Ключи: {list(result.keys())}")
                
                # Проверяем результат на ошибки
                errors = result.get("errors", [])
                
                # Добавляем ошибки из fragment_processing_result
                fragment_result = result.get("fragment_processing_result")
                if fragment_result and hasattr(fragment_result, 'errors') and fragment_result.errors:
                    errors.extend([f"Фрагмент: {error}" for error in fragment_result.errors])
                
                if errors:
                    logger.error(f"Пайплайн завершился с ошибками: {errors}")
                    logger.error(f"❌ Обработка документа {document_id} завершена С ОШИБКАМИ")
                    logger.info(f"Продолжаем выполнение пайплайна несмотря на ошибки в отдельных этапах")
                else:
                    logger.info(f"✅ Пайплайн успешно завершен для документа {document_id}")
                
                # Создаем новый DocumentState из результата
                state_data = {
                    "document_id": result.get("document_id", document_id),
                    "text": result.get("text", text),
                    "processing_stage": ProcessingStage.ERROR if errors else ProcessingStage.COMPLETED,
                    "structure": result.get("structure"),
                    "topic_fragments": result.get("topic_fragments"),
                    "structure_enrichment_result": result.get("structure_enrichment_result"),
                    "fragment_processing_result": result.get("fragment_processing_result"),
                    "errors": errors or [],  # Используем объединенные ошибки или пустой список
                    "cache_key": result.get("cache_key"),
                    "cached_result": result.get("cached_result"),
                    "needs_llm": result.get("needs_llm", False),
                    "is_completed": False if errors else True
                }
                
                # Добавляем временные метки только если они есть в результате
                if result.get("created_at"):
                    state_data["created_at"] = result.get("created_at")
                if result.get("updated_at"):
                    state_data["updated_at"] = result.get("updated_at")
                
                final_state = DocumentState(**state_data)
                if errors:
                    logger.error(f"❌ Обработка документа {document_id} завершена С ОШИБКАМИ")
                else:
                    logger.info(f"✅ Обработка документа {document_id} завершена успешно")
                return final_state
            else:
                # Если результат уже DocumentState
                logger.info(f"Результат - DocumentState. Этап: {result.get('processing_stage')}")
                
                # Проверяем ошибки в DocumentState
                if result.get('errors'):
                    logger.error(f"Пайплайн завершился с ошибками: {result.get('errors')}")
                    # Не прерываем выполнение при ошибках в отдельных этапах
                    # result.processing_stage = ProcessingStage.ERROR
                    # result.is_completed = False
                    logger.info(f"Продолжаем выполнение пайплайна несмотря на ошибки в отдельных этапах")
                
                logger.info(f"Обработка документа {document_id} завершена")
                return result
            
        except Exception as e:
            logger.exception(f"Ошибка обработки документа {document_id}: {e}")  # Используем logger.exception для traceback
            # Создаем DocumentState с ошибкой
            error_state = DocumentState(
                document_id=document_id,
                text=text,
                processing_stage=ProcessingStage.ERROR,
                errors=[str(e)],
                needs_llm=False,
                is_completed=False
            )
            return error_state
    
    def get_stats(self) -> Dict[str, Any]:
        """Получение статистики пайплайна"""
        stats = {
            "stages": {},
            "enabled_stages": [],
            "disabled_stages": []
        }
        
        for stage_name, stage in self.stages.items():
            stats["stages"][stage_name] = stage.get_stats()
            
            if stage.is_enabled():
                stats["enabled_stages"].append(stage_name)
            else:
                stats["disabled_stages"].append(stage_name)
        
        return stats
    
    def update_stage_config(self, stage_name: str, enabled: bool):
        """Обновление конфигурации этапа"""
        if stage_name in self.stages:
            self.stages[stage_name].set_enabled(enabled)
            logger.info(f"Конфигурация этапа {stage_name} обновлена: enabled={enabled}")
        else:
            logger.warning(f"Этап {stage_name} не найден")


# Глобальный экземпляр пайплайна
pipeline = DocumentProcessingPipeline() 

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
from stages.linguistic_analysis import StructureEnrichmentStage

from config import config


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
        self.graph = StateGraph(DocumentState)
        
        # Добавление узлов
        for stage_name, stage in self.stages.items():
            if stage.is_enabled():
                self.graph.add_node(stage_name, stage.process)
                logger.info(f"Добавлен узел: {stage_name}")
        
        # Добавление связей
        self._add_edges()
        
        # Компиляция графа
        self.graph = self.graph.compile()
        
        logger.info("Граф обработки документов построен")
    
    def _add_edges(self):
        """Добавление связей между узлами"""
        
        # Определяем первый узел для entrypoint
        first_node = None
        for stage_name in ["cache_check", "structure_extraction", "topic_fragmentation", "structure_enrichment"]:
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
        if "cache_check" in self.stages and self.stages["cache_check"].is_enabled():
            # Создаем словарь переходов только для включенных этапов
            cache_check_edges = {"end": END}
            
            if "structure_extraction" in self.stages and self.stages["structure_extraction"].is_enabled():
                cache_check_edges["structure_extraction"] = "structure_extraction"
            if "topic_fragmentation" in self.stages and self.stages["topic_fragmentation"].is_enabled():
                cache_check_edges["topic_fragmentation"] = "topic_fragmentation"
            if "structure_enrichment" in self.stages and self.stages["structure_enrichment"].is_enabled():
                cache_check_edges["structure_enrichment"] = "structure_enrichment"

            
            self.graph.add_conditional_edges(
                "cache_check",
                self._should_run_structure_extraction,
                cache_check_edges
            )
            enabled_stages = [k for k in cache_check_edges.keys() if k != "end"]
            logger.info(f"Добавлена условная связь: cache_check -> ({' | '.join(enabled_stages)} | end)")
            
            # Добавляем переходы ТОЛЬКО между этапами, которые могут выполняться после cache_check
            if "structure_extraction" in self.stages and self.stages["structure_extraction"].is_enabled():
                # structure_extraction -> следующий включенный этап
                next_stage = self._get_next_enabled_stage("topic_fragmentation")
                if next_stage:
                    self.graph.add_edge("structure_extraction", next_stage)
                    logger.info(f"Добавлена связь: structure_extraction -> {next_stage}")
                else:
                    self.graph.add_edge("structure_extraction", END)
                    logger.info("Добавлена связь: structure_extraction -> end")
            
            if "topic_fragmentation" in self.stages and self.stages["topic_fragmentation"].is_enabled():
                # Создаем словарь переходов только для включенных этапов
                topic_fragmentation_edges = {"end": END}
                
                if "structure_enrichment" in self.stages and self.stages["structure_enrichment"].is_enabled():
                    topic_fragmentation_edges["structure_enrichment"] = "structure_enrichment"

                
                self.graph.add_conditional_edges(
                    "topic_fragmentation",
                    self._should_run_structure_enrichment,
                    topic_fragmentation_edges
                )
                enabled_stages = [k for k in topic_fragmentation_edges.keys() if k != "end"]
                logger.info(f"Добавлена условная связь: topic_fragmentation -> ({' | '.join(enabled_stages)} | end)")
            
            if "structure_enrichment" in self.stages and self.stages["structure_enrichment"].is_enabled():
                # structure_enrichment -> конец пайплайна
                self.graph.add_edge("structure_enrichment", END)
                logger.info("Добавлена связь: structure_enrichment -> end")
            

        else:
            # Если cache_check отключен, добавляем обычные связи
            if "structure_extraction" in self.stages and self.stages["structure_extraction"].is_enabled():
                self.graph.add_edge("structure_extraction", "structure_enrichment")
                logger.info("Добавлена связь: structure_extraction -> structure_enrichment")
            
            if "structure_enrichment" in self.stages and self.stages["structure_enrichment"].is_enabled():
                self.graph.add_edge("structure_enrichment", END)
                logger.info("Добавлена связь: structure_enrichment -> end")
        
        logger.info("Все связи между узлами добавлены")
    
    def _get_next_enabled_stage(self, start_stage: str) -> str:
        """Находит следующий включенный этап после указанного"""
        stage_order = ["topic_fragmentation", "structure_enrichment"]
        
        try:
            start_index = stage_order.index(start_stage)
            for stage in stage_order[start_index:]:
                if stage in self.stages and self.stages[stage].is_enabled():
                    return stage
        except ValueError:
            pass
        
        return None
    
    def _should_run_structure_extraction(self, state: DocumentState) -> str:
        """Определяет следующий этап после cache_check на основе уже загруженных данных"""
        logger.info(f"🔍 УСЛОВНАЯ ФУНКЦИЯ cache_check вызвана. Этап: {state.processing_stage}")
        logger.info(f"  Структура: {bool(state.structure)}, тематические фрагменты: {bool(state.topic_fragments)}")
        
        # Если структура есть в кэше, пропускаем structure_extraction
        if state.structure:
            logger.info("Структура найдена в кэше, пропускаем structure_extraction")
            
            # Если тематические фрагменты тоже есть в кэше, пропускаем и их
            if state.topic_fragments:
                logger.info("Тематические фрагменты тоже найдены в кэше, пропускаем topic_fragmentation")
                return self._get_next_enabled_stage("structure_enrichment") or "end"
            else:
                logger.info("Тематические фрагменты не найдены, переход к topic_fragmentation")
                return "topic_fragmentation"
        else:
            logger.info("Структура не найдена, переход к structure_extraction")
            return "structure_extraction"

    def _should_run_topic_fragmentation(self, state: DocumentState) -> str:
        """Определяет следующий этап после topic_fragmentation на основе уже загруженных данных"""
        logger.info(f"🔍 УСЛОВНАЯ ФУНКЦИЯ topic_fragmentation вызвана. Этап: {state.processing_stage}")
        logger.info(f"  Тематические фрагменты: {bool(state.topic_fragments)}")
        
        # Проверяем, есть ли ошибки в topic_fragmentation
        topic_fragmentation_errors = [e for e in state.errors if "topic_fragmentation" in e.lower()]
        if topic_fragmentation_errors:
            logger.warning(f"Обнаружены ошибки в topic_fragmentation: {topic_fragmentation_errors}")
            logger.info("Продолжаем выполнение пайплайна несмотря на ошибки topic_fragmentation")
        
        # Простая логика: если тематические фрагменты есть в кэше, пропускаем topic_fragmentation
        if state.topic_fragments:
            logger.info("Тематические фрагменты найдены в кэше, пропускаем topic_fragmentation")
            return self._get_next_enabled_stage("structure_enrichment") or "end"
        else:
            logger.info("Тематические фрагменты не найдены, переход к topic_fragmentation")
            return "topic_fragmentation"

    def _should_run_structure_enrichment(self, state: DocumentState) -> str:
        """Определяет следующий этап после structure_enrichment на основе уже загруженных данных"""
        logger.info(f"🔍 УСЛОВНАЯ ФУНКЦИЯ structure_enrichment вызвана. Этап: {state.processing_stage}")
        logger.info(f"  Обогащение структуры: {bool(state.linguistic_analysis)}")
        
        # Проверяем, есть ли ошибки в предыдущих этапах
        if state.errors:
            logger.warning(f"Обнаружены ошибки в предыдущих этапах: {state.errors}")
            logger.info("Продолжаем выполнение пайплайна несмотря на ошибки")
        
        # Простая логика: если обогащение структуры есть в кэше, пропускаем structure_enrichment
        if state.linguistic_analysis:
            logger.info("Обогащение структуры найдено в кэше, пропускаем structure_enrichment")
            return "end"
        else:
            logger.info("Обогащение структуры не найдено, переход к structure_enrichment")
            return "structure_enrichment"
    
    async def process_document(self, text: str, document_id: str = None) -> DocumentState:
        """Обработка документа"""
        if not document_id:
            document_id = str(uuid.uuid4())
        
        # Создание начального состояния
        initial_state = DocumentState(
            document_id=document_id,
            text=text,
            processing_stage=ProcessingStage.STARTED
        )
        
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
                if errors:
                    logger.error(f"Пайплайн завершился с ошибками: {errors}")
                    initial_state.errors.extend(errors)
                    # Не прерываем выполнение при ошибках в отдельных этапах
                    # initial_state.processing_stage = ProcessingStage.ERROR
                    # initial_state.is_completed = False
                    # logger.info(f"Обработка документа {document_id} завершена с ошибками")
                    # return initial_state
                    logger.info(f"Продолжаем выполнение пайплайна несмотря на ошибки в отдельных этапах")
                else:
                    logger.info(f"Пайплайн успешно завершен для документа {document_id}")
                    initial_state.processing_stage = ProcessingStage.COMPLETED
                    initial_state.is_completed = True
                
                # Создаем новый DocumentState из результата
                final_state = DocumentState(
                    document_id=result.get("document_id", document_id),
                    text=result.get("text", text),
                    processing_stage=result.get("processing_stage", ProcessingStage.COMPLETED),
                    structure=result.get("structure"),
                    topic_fragments=result.get("topic_fragments"),
                    fragment_processing_result=result.get("fragment_processing_result"),
                    linguistic_analysis=result.get("linguistic_analysis"),
                    semantic_roles=result.get("semantic_roles"),
                    llm_results=result.get("llm_results"),
                    errors=result.get("errors", []),
                    cache_key=result.get("cache_key"),
                    needs_llm=result.get("needs_llm", False),
                    is_completed=result.get("is_completed", True)
                )
                logger.info(f"Обработка документа {document_id} завершена успешно")
                return final_state
            else:
                # Если результат уже DocumentState
                logger.info(f"Результат - DocumentState. Этап: {result.processing_stage}")
                
                # Проверяем ошибки в DocumentState
                if result.errors:
                    logger.error(f"Пайплайн завершился с ошибками: {result.errors}")
                    # Не прерываем выполнение при ошибках в отдельных этапах
                    # result.processing_stage = ProcessingStage.ERROR
                    # result.is_completed = False
                    logger.info(f"Продолжаем выполнение пайплайна несмотря на ошибки в отдельных этапах")
                
                logger.info(f"Обработка документа {document_id} завершена")
                return result
            
        except Exception as e:
            logger.exception(f"Ошибка обработки документа {document_id}: {e}")  # Используем logger.exception для traceback
            initial_state.errors.append(str(e))
            initial_state.processing_stage = ProcessingStage.ERROR
            initial_state.is_completed = False
            return initial_state
    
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
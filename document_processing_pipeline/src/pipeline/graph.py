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
from stages.linguistic_analysis import LinguisticAnalysisStage
from stages.semantic_roles import SemanticRolesStage
from stages.llm_processing import LLMProcessingStage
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
            "linguistic_analysis": LinguisticAnalysisStage(),
            "semantic_roles": SemanticRolesStage(),
            "llm_processing": LLMProcessingStage()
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
        for stage_name in ["cache_check", "structure_extraction", "topic_fragmentation", "linguistic_analysis", "semantic_roles", "llm_processing"]:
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
            if "linguistic_analysis" in self.stages and self.stages["linguistic_analysis"].is_enabled():
                cache_check_edges["linguistic_analysis"] = "linguistic_analysis"
            if "semantic_roles" in self.stages and self.stages["semantic_roles"].is_enabled():
                cache_check_edges["semantic_roles"] = "semantic_roles"
            if "llm_processing" in self.stages and self.stages["llm_processing"].is_enabled():
                cache_check_edges["llm_processing"] = "llm_processing"
            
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
                
                if "linguistic_analysis" in self.stages and self.stages["linguistic_analysis"].is_enabled():
                    topic_fragmentation_edges["linguistic_analysis"] = "linguistic_analysis"
                if "semantic_roles" in self.stages and self.stages["semantic_roles"].is_enabled():
                    topic_fragmentation_edges["semantic_roles"] = "semantic_roles"
                if "llm_processing" in self.stages and self.stages["llm_processing"].is_enabled():
                    topic_fragmentation_edges["llm_processing"] = "llm_processing"
                
                self.graph.add_conditional_edges(
                    "topic_fragmentation",
                    self._should_run_topic_fragmentation,
                    topic_fragmentation_edges
                )
                enabled_stages = [k for k in topic_fragmentation_edges.keys() if k != "end"]
                logger.info(f"Добавлена условная связь: topic_fragmentation -> ({' | '.join(enabled_stages)} | end)")
            
            if "linguistic_analysis" in self.stages and self.stages["linguistic_analysis"].is_enabled():
                # linguistic_analysis -> следующий включенный этап
                next_stage = self._get_next_enabled_stage("semantic_roles")
                if next_stage:
                    self.graph.add_edge("linguistic_analysis", next_stage)
                    logger.info(f"Добавлена связь: linguistic_analysis -> {next_stage}")
                else:
                    self.graph.add_edge("linguistic_analysis", END)
                    logger.info("Добавлена связь: linguistic_analysis -> end")
            
            if "semantic_roles" in self.stages and self.stages["semantic_roles"].is_enabled():
                # Условный переход к LLM обработке
                semantic_edges = {"end": END}
                if "llm_processing" in self.stages and self.stages["llm_processing"].is_enabled():
                    semantic_edges["llm_processing"] = "llm_processing"
                
                self.graph.add_conditional_edges(
                    "semantic_roles",
                    self._should_use_llm,
                    semantic_edges
                )
                enabled_llm = "llm_processing" if "llm_processing" in semantic_edges else ""
                logger.info(f"Добавлена условная связь: semantic_roles -> ({enabled_llm} | end)")
            
            if "llm_processing" in self.stages and self.stages["llm_processing"].is_enabled():
                self.graph.add_edge("llm_processing", END)
                logger.info("Добавлена связь: llm_processing -> end")
        else:
            # Если cache_check отключен, добавляем обычные связи
            if "structure_extraction" in self.stages and self.stages["structure_extraction"].is_enabled():
                self.graph.add_edge("structure_extraction", "linguistic_analysis")
                logger.info("Добавлена связь: structure_extraction -> linguistic_analysis")
            
            if "linguistic_analysis" in self.stages and self.stages["linguistic_analysis"].is_enabled():
                self.graph.add_edge("linguistic_analysis", "semantic_roles")
                logger.info("Добавлена связь: linguistic_analysis -> semantic_roles")
            
            if "semantic_roles" in self.stages and self.stages["semantic_roles"].is_enabled():
                self.graph.add_conditional_edges(
                    "semantic_roles",
                    self._should_use_llm,
                    {
                        "llm_processing": "llm_processing",
                        "end": END
                    }
                )
                logger.info("Добавлена условная связь: semantic_roles -> (llm_processing | end)")
            
            if "llm_processing" in self.stages and self.stages["llm_processing"].is_enabled():
                self.graph.add_edge("llm_processing", END)
                logger.info("Добавлена связь: llm_processing -> end")
        
        logger.info("Все связи между узлами добавлены")
    
    def _get_next_enabled_stage(self, start_stage: str) -> str:
        """Находит следующий включенный этап после указанного"""
        stage_order = ["topic_fragmentation", "linguistic_analysis", "semantic_roles", "llm_processing"]
        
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
                return self._get_next_enabled_stage("linguistic_analysis") or "end"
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
        
        # Простая логика: если тематические фрагменты есть в кэше, пропускаем topic_fragmentation
        if state.topic_fragments:
            logger.info("Тематические фрагменты найдены в кэше, пропускаем topic_fragmentation")
            return self._get_next_enabled_stage("linguistic_analysis") or "end"
        else:
            logger.info("Тематические фрагменты не найдены, переход к topic_fragmentation")
            return "topic_fragmentation"

    def _should_run_linguistic_analysis(self, state: DocumentState) -> str:
        """Определяет следующий этап после linguistic_analysis на основе уже загруженных данных"""
        logger.info(f"🔍 УСЛОВНАЯ ФУНКЦИЯ linguistic_analysis вызвана. Этап: {state.processing_stage}")
        logger.info(f"  Лингвистический анализ: {bool(state.linguistic_analysis)}")
        
        # Простая логика: если лингвистический анализ есть в кэше, пропускаем linguistic_analysis
        if state.linguistic_analysis:
            logger.info("Лингвистический анализ найден в кэше, пропускаем linguistic_analysis")
            return self._get_next_enabled_stage("semantic_roles") or "end"
        else:
            logger.info("Лингвистический анализ не найден, переход к linguistic_analysis")
            return "linguistic_analysis"

    def _should_run_semantic_roles(self, state: DocumentState) -> str:
        """Определяет следующий этап после semantic_roles на основе уже загруженных данных"""
        logger.info(f"🔍 УСЛОВНАЯ ФУНКЦИЯ semantic_roles вызвана. Этап: {state.processing_stage}")
        logger.info(f"  Семантические роли: {bool(state.semantic_roles)}")
        
        # Простая логика: если семантические роли есть в кэше, пропускаем semantic_roles
        if state.semantic_roles:
            logger.info("Семантические роли найдены в кэше, пропускаем semantic_roles")
            return self._get_next_enabled_stage("llm_processing") or "end"
        else:
            logger.info("Семантические роли не найдены, переход к semantic_roles")
            return "semantic_roles"

    def _should_use_llm(self, state: DocumentState) -> str:
        """Определение, нужно ли использовать LLM"""
        # TODO: Реализовать логику определения необходимости LLM обработки
        # Например, на основе сложности текста, качества результатов предыдущих этапов и т.д.
        
        if state.needs_llm:
            return "llm_processing"
        else:
            return "end"
    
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
                if result.get("errors"):
                    logger.error(f"Пайплайн завершился с ошибками: {result.get('errors')}")  # Ошибки кэша - критические
                    initial_state.errors.extend(result.get("errors", []))
                    initial_state.processing_stage = ProcessingStage.ERROR
                    initial_state.is_completed = False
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
                    result.processing_stage = ProcessingStage.ERROR
                    result.is_completed = False
                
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
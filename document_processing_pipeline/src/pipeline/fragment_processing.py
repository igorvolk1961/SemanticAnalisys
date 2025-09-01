"""
Пайплайн для параллельной обработки фрагментов
"""

import asyncio
import uuid
from typing import Dict, Any, List
from loguru import logger

from langgraph.graph import StateGraph, END

import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import FragmentState, FragmentProcessingResult, ProcessingStage
from fragment_models.fragment_processing_stages import FragmentProcessingState, FragmentProcessingStage
from stages.fragment_linguistic_analysis import FragmentLinguisticAnalysisStage
from stages.fragment_simple_coreference import FragmentSimpleCoreferenceStage
from stages.fragment_llm_coreference import FragmentLLMCoreferenceStage
from config import config


class FragmentProcessingPipeline:
    """Пайплайн для обработки отдельного фрагмента"""
    
    def __init__(self):
        self.graph = None
        self.stages = {}
        self._init_stages()
        self._build_graph()
    
    def _init_stages(self):
        """Инициализация этапов обработки фрагмента"""
        self.stages = {
            "linguistic_analysis": FragmentLinguisticAnalysisStage(),
            "simple_coreference": FragmentSimpleCoreferenceStage(),
            "llm_coreference": FragmentLLMCoreferenceStage(),
            # TODO: Добавить остальные этапы
            # "simple_ellipsis": FragmentSimpleEllipsisStage(),
            # "llm_ellipsis": FragmentLLMEllipsisStage(),
            # "ner_spacy": FragmentNERSpacyStage(),
            # "zeroshot_classification": FragmentZeroShotClassificationStage(),
            # "rule_based_actions": FragmentRuleBasedActionsStage(),
            # "llm_actions": FragmentLLMActionsStage(),
            # "syntactic_parsing": FragmentSyntacticParsingStage(),
            # "rule_based_roles": FragmentRuleBasedRolesStage(),
            # "llm_roles": FragmentLLMRolesStage()
        }
        
        # Настройка этапов из конфигурации
        pipeline_config = config.get_pipeline_config()
        for stage_name, enabled in pipeline_config.stages.items():
            if stage_name in self.stages:
                self.stages[stage_name].set_enabled(enabled)
    
    def _build_graph(self):
        """Построение графа обработки фрагмента"""
        logger.info("Построение графа обработки фрагмента...")
        
        # Создание графа
        self.graph = StateGraph(FragmentProcessingState)
        
        # Добавление узлов
        for stage_name, stage in self.stages.items():
            if stage.is_enabled():
                self.graph.add_node(stage_name, stage.process)
                logger.info(f"Добавлен узел фрагмента: {stage_name}")
        
        # Добавление связей
        self._add_edges()
        
        # Компиляция графа
        self.graph = self.graph.compile()
        
        logger.info("Граф обработки фрагмента построен")
    
    def _add_edges(self):
        """Добавление связей между узлами фрагмента"""
        
        # Определяем первый узел для entrypoint
        first_node = None
        for stage_name in ["linguistic_analysis", "semantic_roles", "llm_processing"]:
            if stage_name in self.stages and self.stages[stage_name].is_enabled():
                first_node = stage_name
                break
        
        if not first_node:
            logger.warning("Нет активных этапов для обработки фрагмента")
            return
        
        # Устанавливаем entrypoint
        self.graph.set_entry_point(first_node)
        logger.info(f"Установлен entrypoint фрагмента: {first_node}")
        
        # Добавляем последовательные связи
        if "linguistic_analysis" in self.stages and self.stages["linguistic_analysis"].is_enabled():
            next_stage = self._get_next_enabled_stage("semantic_roles")
            if next_stage:
                self.graph.add_edge("linguistic_analysis", next_stage)
                logger.info(f"Добавлена связь фрагмента: linguistic_analysis -> {next_stage}")
            else:
                self.graph.add_edge("linguistic_analysis", END)
                logger.info("Добавлена связь фрагмента: linguistic_analysis -> end")
        
        if "semantic_roles" in self.stages and self.stages["semantic_roles"].is_enabled():
            next_stage = self._get_next_enabled_stage("llm_processing")
            if next_stage:
                self.graph.add_edge("semantic_roles", next_stage)
                logger.info(f"Добавлена связь фрагмента: semantic_roles -> {next_stage}")
            else:
                self.graph.add_edge("semantic_roles", END)
                logger.info("Добавлена связь фрагмента: semantic_roles -> end")
        
        if "llm_processing" in self.stages and self.stages["llm_processing"].is_enabled():
            self.graph.add_edge("llm_processing", END)
            logger.info("Добавлена связь фрагмента: llm_processing -> end")
        
        logger.info("Все связи между узлами фрагмента добавлены")
    
    def _get_next_enabled_stage(self, start_stage: str) -> str:
        """Находит следующий включенный этап после указанного"""
        stage_order = ["semantic_roles", "llm_processing"]
        
        try:
            start_index = stage_order.index(start_stage)
            for stage in stage_order[start_index:]:
                if stage in self.stages and self.stages[stage].is_enabled():
                    return stage
        except ValueError:
            pass
        
        return None
    
    async def process_fragment(self, fragment_data: Dict[str, Any], document_id: str) -> FragmentProcessingState:
        """Обработка одного фрагмента"""
        fragment_id = str(uuid.uuid4())
        
        # Создание начального состояния фрагмента
        initial_state = FragmentProcessingState(
            fragment_id=fragment_id,
            document_id=document_id,
            fragment_number=fragment_data.get("fragment_number", 0),
            topic=fragment_data.get("topic", ""),
            content=fragment_data.get("content", "")
        )
        
        logger.info(f"Начало обработки фрагмента {fragment_id} (документ {document_id})")
        logger.info(f"Тема: {initial_state.topic}")
        
        try:
            # Запуск пайплайна фрагмента
            logger.info("Запуск графа обработки фрагмента...")
            result = await self.graph.ainvoke(initial_state)
            logger.info(f"Граф фрагмента завершил выполнение. Тип результата: {type(result)}")
            
            # LangGraph возвращает словарь, нужно преобразовать обратно в FragmentProcessingState
            if isinstance(result, dict):
                logger.info(f"Результат фрагмента - словарь. Ключи: {list(result.keys())}")
                
                # Проверяем результат на ошибки
                if result.get("errors"):
                    logger.error(f"Пайплайн фрагмента завершился с ошибками: {result.get('errors')}")
                    initial_state.errors.extend(result.get("errors", []))
                    initial_state.is_completed = False
                else:
                    logger.info(f"Пайплайн фрагмента успешно завершен для фрагмента {fragment_id}")
                    initial_state.is_completed = True
                
                # Создаем новый FragmentProcessingState из результата
                final_state = FragmentProcessingState(
                    fragment_id=result.get("fragment_id", fragment_id),
                    document_id=result.get("document_id", document_id),
                    fragment_number=result.get("fragment_number", 0),
                    topic=result.get("topic", ""),
                    content=result.get("content", ""),
                    linguistic_analysis=result.get("linguistic_analysis"),
                    simple_coreference=result.get("simple_coreference"),
                    llm_coreference=result.get("llm_coreference"),
                    errors=result.get("errors", []),
                    cache_key=result.get("cache_key"),
                    is_completed=result.get("is_completed", True)
                )
                logger.info(f"Обработка фрагмента {fragment_id} завершена успешно")
                return final_state
            else:
                # Если результат уже FragmentProcessingState
                logger.info(f"Результат фрагмента - FragmentProcessingState. Завершен: {result.is_completed}")
                
                # Проверяем ошибки в FragmentProcessingState
                if result.errors:
                    logger.error(f"Пайплайн фрагмента завершился с ошибками: {result.errors}")
                    result.is_completed = False
                
                logger.info(f"Обработка фрагмента {fragment_id} завершена")
                return result
            
        except Exception as e:
            logger.exception(f"Ошибка обработки фрагмента {fragment_id}: {e}")
            initial_state.errors.append(str(e))
            initial_state.is_completed = False
            return initial_state


class ParallelFragmentProcessor:
    """Процессор для параллельной обработки всех фрагментов документа"""
    
    def __init__(self):
        self.fragment_pipeline = FragmentProcessingPipeline()
    
    async def process_all_fragments(self, topic_fragments: Dict[str, Any], document_id: str) -> FragmentProcessingResult:
        """Параллельная обработка всех фрагментов документа"""
        logger.info(f"Начало параллельной обработки фрагментов для документа {document_id}")
        
        # Извлекаем все фрагменты из структуры
        all_fragments = []
        self._extract_fragments(topic_fragments, all_fragments)
        
        logger.info(f"Найдено {len(all_fragments)} фрагментов для обработки")
        
        # Создаем задачи для параллельной обработки
        tasks = []
        for fragment_data in all_fragments:
            task = self.fragment_pipeline.process_fragment(fragment_data, document_id)
            tasks.append(task)
        
        # Запускаем параллельную обработку
        logger.info("Запуск параллельной обработки фрагментов...")
        start_time = asyncio.get_event_loop().time()
        
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            processing_time = asyncio.get_event_loop().time() - start_time
            
            # Обрабатываем результаты
            processed_fragments = []
            failed_count = 0
            errors = []
            
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"Ошибка обработки фрагмента {i}: {result}")
                    failed_count += 1
                    errors.append(f"Фрагмент {i}: {str(result)}")
                else:
                    processed_fragments.append(result)
                    if not result.is_completed:
                        failed_count += 1
            
            logger.info(f"Параллельная обработка завершена за {processing_time:.2f} секунд")
            logger.info(f"Обработано: {len(processed_fragments)}, с ошибками: {failed_count}")
            
            return FragmentProcessingResult(
                document_id=document_id,
                fragments=processed_fragments,
                total_fragments=len(all_fragments),
                processed_fragments=len(processed_fragments),
                failed_fragments=failed_count,
                processing_time=processing_time,
                errors=errors
            )
            
        except Exception as e:
            logger.exception(f"Критическая ошибка параллельной обработки фрагментов: {e}")
            return FragmentProcessingResult(
                document_id=document_id,
                fragments=[],
                total_fragments=len(all_fragments),
                processed_fragments=0,
                failed_fragments=len(all_fragments),
                errors=[f"Критическая ошибка: {str(e)}"]
            )
    
    def _extract_fragments(self, data: Any, fragments: List[Dict[str, Any]], path: str = ""):
        """Рекурсивно извлекает все фрагменты из структуры документа"""
        if isinstance(data, dict):
            if "fragments" in data and isinstance(data["fragments"], list):
                # Найден массив фрагментов
                for fragment in data["fragments"]:
                    if isinstance(fragment, dict) and "content" in fragment:
                        fragments.append(fragment)
            else:
                # Рекурсивно обрабатываем все значения
                for key, value in data.items():
                    self._extract_fragments(value, fragments, f"{path}.{key}" if path else key)
        elif isinstance(data, list):
            # Обрабатываем каждый элемент списка
            for i, item in enumerate(data):
                self._extract_fragments(item, fragments, f"{path}[{i}]" if path else f"[{i}]")


# Глобальный экземпляр процессора фрагментов
fragment_processor = ParallelFragmentProcessor()

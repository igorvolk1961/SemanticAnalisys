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
        # Получаем конфигурацию
        pipeline_config = config.get_pipeline_config()
        fragment_stages_config = pipeline_config.fragment_stages
        
        # Создаем только включенные этапы
        self.stages = {}
        
        # Этапы, которые могут быть включены
        available_stages = {
            "linguistic_analysis": FragmentLinguisticAnalysisStage,
            "simple_coreference": FragmentSimpleCoreferenceStage,
            "llm_coreference": FragmentLLMCoreferenceStage,
            # TODO: Добавить остальные этапы
            # "simple_ellipsis": FragmentSimpleEllipsisStage,
            # "llm_ellipsis": FragmentLLMEllipsisStage,
            # "ner_spacy": FragmentNERSpacyStage,
            # "zeroshot_classification": FragmentZeroShotClassificationStage,
            # "rule_based_actions": FragmentRuleBasedActionsStage,
            # "llm_actions": FragmentLLMActionsStage,
            # "syntactic_parsing": FragmentSyntacticParsingStage,
            # "rule_based_roles": FragmentRuleBasedRolesStage,
            # "llm_roles": FragmentLLMRolesStage
        }
        
        # Создаем только включенные этапы
        for stage_name, stage_class in available_stages.items():
            enabled = fragment_stages_config.get(stage_name, False)
            if enabled:
                self.stages[stage_name] = stage_class()
                logger.info(f"Этап фрагмента {stage_name}: включен")
            else:
                logger.info(f"Этап фрагмента {stage_name}: отключен")
    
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
        for stage_name in ["linguistic_analysis", "simple_coreference", "llm_coreference"]:
            if stage_name in self.stages:
                first_node = stage_name
                break
        
        if not first_node:
            logger.warning("Нет активных этапов для обработки фрагмента")
            return
        
        # Устанавливаем entrypoint
        self.graph.set_entry_point(first_node)
        logger.info(f"Установлен entrypoint фрагмента: {first_node}")
        
        # Добавляем последовательные связи
        if "linguistic_analysis" in self.stages:
            next_stage = self._get_next_enabled_stage("simple_coreference")
            if next_stage:
                self.graph.add_edge("linguistic_analysis", next_stage)
                logger.info(f"Добавлена связь фрагмента: linguistic_analysis -> {next_stage}")
            else:
                self.graph.add_edge("linguistic_analysis", END)
                logger.info("Добавлена связь фрагмента: linguistic_analysis -> end")
        
        if "simple_coreference" in self.stages:
            next_stage = self._get_next_enabled_stage("llm_coreference")
            if next_stage:
                self.graph.add_edge("simple_coreference", next_stage)
                logger.info(f"Добавлена связь фрагмента: simple_coreference -> {next_stage}")
            else:
                self.graph.add_edge("simple_coreference", END)
                logger.info("Добавлена связь фрагмента: simple_coreference -> end")
        
        if "llm_coreference" in self.stages:
            self.graph.add_edge("llm_coreference", END)
            logger.info("Добавлена связь фрагмента: llm_coreference -> end")
        
        logger.info("Все связи между узлами фрагмента добавлены")
    
    def _get_stages_to_skip(self, force_restart_from_stage: str) -> list:
        """Определяет, какие этапы обработки фрагментов нужно пропустить на основе force_restart_from_stage"""
        
        # Маппинг этапов основного пайплайна на этапы фрагментов
        stage_mapping = {
            # Основные этапы пайплайна
            "cache_check": [],
            "structure_extraction": [],
            "topic_fragmentation": [],
            "structure_enrichment": [],
            
            # Этапы обработки фрагментов (эквивалент structure_enrichment)
            "linguistic_analysis": [],
            "simple_coreference": ["linguistic_analysis"],
            "llm_coreference": ["linguistic_analysis", "simple_coreference"],
            "simple_ellipsis": ["linguistic_analysis", "simple_coreference", "llm_coreference"],
            "llm_ellipsis": ["linguistic_analysis", "simple_coreference", "llm_coreference", "simple_ellipsis"],
            "ner_spacy": ["linguistic_analysis", "simple_coreference", "llm_coreference", "simple_ellipsis", "llm_ellipsis"],
            "zeroshot_classification": ["linguistic_analysis", "simple_coreference", "llm_coreference", "simple_ellipsis", "llm_ellipsis", "ner_spacy"],
            "rule_based_actions": ["linguistic_analysis", "simple_coreference", "llm_coreference", "simple_ellipsis", "llm_ellipsis", "ner_spacy", "zeroshot_classification"],
            "llm_actions": ["linguistic_analysis", "simple_coreference", "llm_coreference", "simple_ellipsis", "llm_ellipsis", "ner_spacy", "zeroshot_classification", "rule_based_actions"],
            "syntactic_parsing": ["linguistic_analysis", "simple_coreference", "llm_coreference", "simple_ellipsis", "llm_ellipsis", "ner_spacy", "zeroshot_classification", "rule_based_actions", "llm_actions"],
            "rule_based_roles": ["linguistic_analysis", "simple_coreference", "llm_coreference", "simple_ellipsis", "llm_ellipsis", "ner_spacy", "zeroshot_classification", "rule_based_actions", "llm_actions", "syntactic_parsing"],
            "llm_roles": ["linguistic_analysis", "simple_coreference", "llm_coreference", "simple_ellipsis", "llm_ellipsis", "ner_spacy", "zeroshot_classification", "rule_based_actions", "llm_actions", "syntactic_parsing", "rule_based_roles"]
        }
        
        # Если это этап основного пайплайна, не пропускаем никакие этапы фрагментов
        if force_restart_from_stage in ["cache_check", "structure_extraction", "topic_fragmentation", "structure_enrichment"]:
            return []
        
        # Если это этап обработки фрагментов, возвращаем список этапов для пропуска
        return stage_mapping.get(force_restart_from_stage, [])
    
    def _get_next_enabled_stage(self, start_stage: str) -> str:
        """Находит следующий включенный этап после указанного"""
        stage_order = ["simple_coreference", "llm_coreference"]
        
        try:
            start_index = stage_order.index(start_stage)
            for stage in stage_order[start_index:]:
                if stage in self.stages:
                    return stage
        except ValueError:
            pass
        
        return None
    
    async def process_fragment(self, fragment_data: Dict[str, Any], document_id: str, stages_to_skip: list = None) -> FragmentProcessingState:
        """Обработка одного фрагмента"""
        if stages_to_skip is None:
            stages_to_skip = []
            
        fragment_id = str(uuid.uuid4())
        
        # Создание начального состояния фрагмента
        initial_state = FragmentProcessingState(
            fragment_id=fragment_id,
            document_id=document_id,
            fragment_number=fragment_data.get("fragment_number", 0),
            topic=fragment_data.get("topic", ""),
            content=fragment_data.get("content", "")
        )
        
        # Добавляем информацию о пропускаемых этапах в состояние
        initial_state.stages_to_skip = stages_to_skip
        
        logger.info(f"Начало обработки фрагмента {fragment_id} (документ {document_id})")
        logger.info(f"Тема: {initial_state.topic}")
        if stages_to_skip:
            logger.info(f"Пропускаемые этапы: {', '.join(stages_to_skip)}")
        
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
        
        # Проверяем конфигурацию отладки
        from config import ConfigManager
        config_manager = ConfigManager()
        config = config_manager.get_config()
        debug_config = config.get("debug", {})
        force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
        debug_fragment_config = debug_config.get("debug_fragment", {})
        
        # Извлекаем все фрагменты из структуры
        all_fragments = []
        self._extract_fragments(topic_fragments, all_fragments)
        
        logger.info(f"Найдено {len(all_fragments)} фрагментов для обработки")
        
        # Проверяем кэш результатов обработки фрагментов
        cached_result = None
        should_use_cache = False
        
        # Если указан force_restart_from_stage, то не используем кэш фрагментов
        if force_restart_from_stage:
            logger.info(f"Принудительный перезапуск с этапа {force_restart_from_stage} - не используем кэш фрагментов")
            
            # Определяем, какие этапы обработки фрагментов нужно пропустить
            stages_to_skip = self.fragment_pipeline._get_stages_to_skip(force_restart_from_stage)
            if stages_to_skip:
                logger.info(f"Пропускаем этапы обработки фрагментов: {', '.join(stages_to_skip)}")
        else:
            from cache.manager import cache_manager
            cached_result = cache_manager.get(document_id, "fragment_processing")
            
            if cached_result:
                # Проверяем логику кэширования
                should_use_cache = self._should_use_fragment_cache(
                    cached_result, 
                    debug_fragment_config
                )
                
                if should_use_cache:
                    logger.info("Используем кэшированные результаты обработки фрагментов")
                    # Безопасно получаем статистику для логирования
                    if isinstance(cached_result, dict):
                        processed = cached_result.get('processed_fragments', 0)
                        total = cached_result.get('total_fragments', 0)
                    else:
                        processed = cached_result.processed_fragments
                        total = cached_result.total_fragments
                    logger.info(f"Кэшировано: {processed}/{total} фрагментов")
                    return cached_result
                else:
                    logger.info("Кэш найден, но не используется (требуется перезапуск)")
        
        # Создаем задачи для параллельной обработки
        tasks = []
        stages_to_skip = []
        if force_restart_from_stage:
            stages_to_skip = self.fragment_pipeline._get_stages_to_skip(force_restart_from_stage)
        
        for fragment_data in all_fragments:
            # Проверяем, нужно ли обрабатывать этот фрагмент
            if self._should_process_fragment(fragment_data, debug_fragment_config):
                # Передаем информацию о пропускаемых этапах
                task = self.fragment_pipeline.process_fragment(fragment_data, document_id, stages_to_skip)
                tasks.append(task)
            else:
                logger.info(f"Пропускаем фрагмент {fragment_data.get('fragment_number', 'unknown')} (не в зоне отладки)")
        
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
            
            result = FragmentProcessingResult(
                document_id=document_id,
                fragments=processed_fragments,
                total_fragments=len(all_fragments),
                processed_fragments=len(processed_fragments),
                failed_fragments=failed_count,
                processing_time=processing_time,
                errors=errors
            )
            
            # Сохраняем в кэш
            from cache.manager import cache_manager
            cache_manager.set(document_id, "fragment_processing", result)
            logger.info("Результаты обработки фрагментов сохранены в кэш")
            
            return result
            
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
    
    def _should_use_fragment_cache(self, cached_result, debug_fragment_config):
        """Проверяет, нужно ли использовать кэш фрагментов"""
        # Если включена отладка конкретного фрагмента - не используем кэш
        if debug_fragment_config.get("enabled", False):
            logger.info("Отладка конкретного фрагмента включена - не используем кэш")
            return False
        
        # Проверяем тип cached_result и обрабатываем соответственно
        if isinstance(cached_result, dict):
            # Если это словарь из кэша
            processed_fragments = cached_result.get('processed_fragments', 0)
            total_fragments = cached_result.get('total_fragments', 0)
            errors = cached_result.get('errors', [])
        else:
            # Если это объект FragmentProcessingResult
            processed_fragments = cached_result.processed_fragments
            total_fragments = cached_result.total_fragments
            errors = cached_result.errors
        
        # Проверяем, что есть фрагменты для обработки
        if total_fragments == 0:
            logger.info("В кэше нет фрагментов для обработки - не используем кэш")
            return False
        
        # Проверяем, что все фрагменты обработаны
        if processed_fragments != total_fragments:
            logger.info(f"Не все фрагменты обработаны ({processed_fragments}/{total_fragments}) - не используем кэш")
            return False
        
        # Проверяем, что нет ошибок
        if errors:
            logger.info("В кэше есть ошибки - не используем кэш")
            return False
        
        logger.info("Все условия для использования кэша выполнены")
        return True
    
    def _should_process_fragment(self, fragment_data, debug_fragment_config):
        """Проверяет, нужно ли обрабатывать конкретный фрагмент"""
        if not debug_fragment_config.get("enabled", False):
            return True  # Обрабатываем все фрагменты
        
        # Проверяем соответствие номерам в конфигурации
        fragment_number = fragment_data.get("fragment_number")
        section_number = fragment_data.get("section_number")
        subsection_number = fragment_data.get("subsection_number")
        subsubsection_number = fragment_data.get("subsubsection_number")
        
        # Проверяем каждый уровень
        if debug_fragment_config.get("fragment_number") is not None:
            if fragment_number != debug_fragment_config.get("fragment_number"):
                return False
        
        if debug_fragment_config.get("section_number") is not None:
            if section_number != debug_fragment_config.get("section_number"):
                return False
        
        if debug_fragment_config.get("subsection_number") is not None:
            if subsection_number != debug_fragment_config.get("subsection_number"):
                return False
        
        if debug_fragment_config.get("subsubsection_number") is not None:
            if subsubsection_number != debug_fragment_config.get("subsubsection_number"):
                return False
        
        logger.info(f"Фрагмент {fragment_number} соответствует критериям отладки")
        return True
    
    def _extract_fragments(self, data: Any, fragments: List[Dict[str, Any]], path: str = ""):
        """Рекурсивно извлекает все фрагменты из структуры документа"""
        if isinstance(data, dict):
            # Проверяем, есть ли фрагменты в текущем уровне
            if "fragments" in data and isinstance(data["fragments"], list):
                # Найден массив фрагментов
                for fragment in data["fragments"]:
                    if isinstance(fragment, dict) and "content" in fragment:
                        # Добавляем информацию о секции, если есть
                        if "section_number" in data:
                            fragment["section_number"] = data["section_number"]
                        if "section_title" in data:
                            fragment["section_title"] = data["section_title"]
                        fragments.append(fragment)
                        logger.debug(f"Найден фрагмент {fragment.get('fragment_number', 'unknown')} в {path}")
            
            # Рекурсивно обрабатываем все значения
            for key, value in data.items():
                self._extract_fragments(value, fragments, f"{path}.{key}" if path else key)
        elif isinstance(data, list):
            # Обрабатываем каждый элемент списка
            for i, item in enumerate(data):
                self._extract_fragments(item, fragments, f"{path}[{i}]" if path else f"[{i}]")


# Глобальный экземпляр процессора фрагментов
fragment_processor = ParallelFragmentProcessor()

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
from stages.fragment_simple_ellipsis import FragmentSimpleEllipsisStage
from stages.fragment_llm_ellipsis_validation import FragmentLLMEllipsisValidationStage
from stages.fragment_text_update import FragmentTextUpdateStage
from stages.fragment_rule_based_actions import FragmentRuleBasedActionsStage
from stages.fragment_entity_builder import FragmentEntityBuilderStage
from config import config
from constants import (
    LINGUISTIC_ANALYSIS, SIMPLE_COREFERENCE, LLM_COREFERENCE, SIMPLE_ELLIPSIS, LLM_ELLIPSIS, TEXT_UPDATE,
    RULE_BASED_ACTIONS, ENTITY_BUILDER, LLM_ACTIONS, NER_SPACY, ZEROSHOT_CLASSIFICATION, 
    SYNTACTIC_PARSING, RULE_BASED_ROLES, LLM_ROLES,
    ALL_STAGES_ORDER, FRAGMENT_STAGES
)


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
            LINGUISTIC_ANALYSIS: FragmentLinguisticAnalysisStage,
            SIMPLE_COREFERENCE: FragmentSimpleCoreferenceStage,
            LLM_COREFERENCE: FragmentLLMCoreferenceStage,
            SIMPLE_ELLIPSIS: FragmentSimpleEllipsisStage,
            LLM_ELLIPSIS: FragmentLLMEllipsisValidationStage,
            TEXT_UPDATE: FragmentTextUpdateStage,
            RULE_BASED_ACTIONS: FragmentRuleBasedActionsStage,
            ENTITY_BUILDER: FragmentEntityBuilderStage,
            # TODO: Добавить остальные этапы
            # "ner_spacy": FragmentNERSpacyStage,
            # "zeroshot_classification": FragmentZeroShotClassificationStage,
            # "llm_actions": FragmentLLMActionsStage,
            # "syntactic_parsing": FragmentSyntacticParsingStage,
            # "rule_based_roles": FragmentRuleBasedRolesStage,
            # "llm_roles": FragmentLLMRolesStage
        }
        
        # Создаем только включенные этапы
        for stage_name, stage_class in available_stages.items():
            enabled = fragment_stages_config.get(stage_name, False)
            if enabled:
                # Специальная логика для LLM этапов
                if stage_name in [LLM_COREFERENCE, LLM_ELLIPSIS]:
                    try:
                        # Создаем LLM бэкенд
                        llm_backend = self._create_llm_backend()
                        if llm_backend:
                            self.stages[stage_name] = stage_class(llm_backend)
                            logger.info(f"Этап фрагмента {stage_name}: включен с LLM бэкендом")
                        else:
                            logger.warning(f"Не удалось создать LLM бэкенд для {stage_name} - этап отключен")
                    except Exception as e:
                        logger.error(f"Ошибка создания LLM этапа {stage_name}: {e} - этап отключен")
                else:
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
    
    def _create_llm_backend(self):
        """Создает LLM бэкенд на основе конфигурации"""
        try:
            from backends.base import create_backend
            
            # Получаем конфигурацию бэкенда
            backend_config = config.get_backend_config()
            
            # Создаем бэкенд
            llm_backend = create_backend(backend_config)
            
            if llm_backend:
                logger.info(f"LLM бэкенд создан: {type(llm_backend).__name__}")
                return llm_backend
            else:
                logger.error("Не удалось создать LLM бэкенд")
                return None
                
        except Exception as e:
            logger.error(f"Ошибка создания LLM бэкенда: {e}")
            return None
    
    def _add_edges(self):
        """Добавление связей между узлами фрагмента"""
        
        # Определяем первый узел для entrypoint
        first_node = None
        for stage_name in [LINGUISTIC_ANALYSIS, RULE_BASED_ACTIONS, SIMPLE_COREFERENCE, LLM_COREFERENCE, SIMPLE_ELLIPSIS, LLM_ELLIPSIS]:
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
        if LINGUISTIC_ANALYSIS in self.stages:
            next_stage = self._get_next_enabled_stage(LINGUISTIC_ANALYSIS)
            if next_stage:
                self.graph.add_edge(LINGUISTIC_ANALYSIS, next_stage)
                logger.info(f"Добавлена связь фрагмента: {LINGUISTIC_ANALYSIS} -> {next_stage}")
            else:
                self.graph.add_edge(LINGUISTIC_ANALYSIS, END)
                logger.info(f"Добавлена связь фрагмента: {LINGUISTIC_ANALYSIS} -> end")
        
        if RULE_BASED_ACTIONS in self.stages:
            # Поскольку LLM_ACTIONS отключен, следующий этап - ENTITY_BUILDER
            if ENTITY_BUILDER in self.stages:
                self.graph.add_edge(RULE_BASED_ACTIONS, ENTITY_BUILDER)
                logger.info(f"Добавлена связь фрагмента: {RULE_BASED_ACTIONS} -> {ENTITY_BUILDER}")
            else:
                # Если ENTITY_BUILDER тоже отключен, идем к SIMPLE_COREFERENCE
                next_stage = self._get_next_enabled_stage(RULE_BASED_ACTIONS)
                if next_stage:
                    self.graph.add_edge(RULE_BASED_ACTIONS, next_stage)
                    logger.info(f"Добавлена связь фрагмента: {RULE_BASED_ACTIONS} -> {next_stage}")
                else:
                    self.graph.add_edge(RULE_BASED_ACTIONS, END)
                    logger.info(f"Добавлена связь фрагмента: {RULE_BASED_ACTIONS} -> end")
        
        if ENTITY_BUILDER in self.stages:
            next_stage = self._get_next_enabled_stage(ENTITY_BUILDER)
            if next_stage:
                self.graph.add_edge(ENTITY_BUILDER, next_stage)
                logger.info(f"Добавлена связь фрагмента: {ENTITY_BUILDER} -> {next_stage}")
            else:
                self.graph.add_edge(ENTITY_BUILDER, END)
                logger.info(f"Добавлена связь фрагмента: {ENTITY_BUILDER} -> end")
        
        if SIMPLE_COREFERENCE in self.stages:
            next_stage = self._get_next_enabled_stage(LLM_COREFERENCE)
            if next_stage:
                self.graph.add_edge(SIMPLE_COREFERENCE, next_stage)
                logger.info(f"Добавлена связь фрагмента: {SIMPLE_COREFERENCE} -> {next_stage}")
            else:
                self.graph.add_edge(SIMPLE_COREFERENCE, END)
                logger.info(f"Добавлена связь фрагмента: {SIMPLE_COREFERENCE} -> end")
        
        if LLM_COREFERENCE in self.stages:
            next_stage = self._get_next_enabled_stage(SIMPLE_ELLIPSIS)
            if next_stage:
                self.graph.add_edge(LLM_COREFERENCE, next_stage)
                logger.info(f"Добавлена связь фрагмента: {LLM_COREFERENCE} -> {next_stage}")
            else:
                self.graph.add_edge(LLM_COREFERENCE, END)
                logger.info(f"Добавлена связь фрагмента: {LLM_COREFERENCE} -> end")
        
        if SIMPLE_ELLIPSIS in self.stages:
            # SIMPLE_ELLIPSIS должен идти перед LLM_ELLIPSIS
            if LLM_ELLIPSIS in self.stages:
                self.graph.add_edge(SIMPLE_ELLIPSIS, LLM_ELLIPSIS)
                logger.info(f"Добавлена связь фрагмента: {SIMPLE_ELLIPSIS} -> {LLM_ELLIPSIS}")
            else:
                next_stage = self._get_next_enabled_stage(SIMPLE_ELLIPSIS)
                if next_stage:
                    self.graph.add_edge(SIMPLE_ELLIPSIS, next_stage)
                    logger.info(f"Добавлена связь фрагмента: {SIMPLE_ELLIPSIS} -> {next_stage}")
                else:
                    self.graph.add_edge(SIMPLE_ELLIPSIS, END)
                    logger.info(f"Добавлена связь фрагмента: {SIMPLE_ELLIPSIS} -> end")
        
        if LLM_ELLIPSIS in self.stages:
            next_stage = self._get_next_enabled_stage(LLM_ELLIPSIS)
            if next_stage:
                self.graph.add_edge(LLM_ELLIPSIS, next_stage)
                logger.info(f"Добавлена связь фрагмента: {LLM_ELLIPSIS} -> {next_stage}")
            else:
                self.graph.add_edge(LLM_ELLIPSIS, END)
                logger.info(f"Добавлена связь фрагмента: {LLM_ELLIPSIS} -> end")
        
        
        logger.info("Все связи между узлами фрагмента добавлены")
    
    def _get_stages_to_skip(self, force_restart_from_stage: str) -> list:
        """Определяет, какие этапы нужно пропустить на основе force_restart_from_stage"""
        
        # Если этап не найден в списке
        if force_restart_from_stage not in ALL_STAGES_ORDER:
            logger.warning(f"Неизвестный этап: {force_restart_from_stage}")
            return []
        
        # Находим индекс указанного этапа
        start_index = ALL_STAGES_ORDER.index(force_restart_from_stage)
        
        # Пропускаем все этапы, которые идут ДО указанного этапа
        stages_to_skip = ALL_STAGES_ORDER[:start_index]
        
        if stages_to_skip:
            logger.info(f"Пропускаем этапы до {force_restart_from_stage}: {stages_to_skip}")
        else:
            logger.info(f"Начинаем с первого этапа: {force_restart_from_stage}")
        
        return stages_to_skip
    
    def _get_next_enabled_stage(self, start_stage: str) -> str:
        """Находит следующий включенный этап после указанного"""
        try:
            start_index = ALL_STAGES_ORDER.index(start_stage)
            # Ищем следующий включенный этап после указанного
            for stage in ALL_STAGES_ORDER[start_index + 1:]:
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
            global_fragment_number=fragment_data.get("global_fragment_number", 0),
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
                has_errors = bool(result.get("errors"))
                if has_errors:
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
                    global_fragment_number=result.get("global_fragment_number", 0),
                    topic=result.get("topic", ""),
                    content=result.get("content", ""),
                    linguistic_analysis=result.get(LINGUISTIC_ANALYSIS),
                    simple_coreference=result.get(SIMPLE_COREFERENCE),
                    llm_coreference=result.get(LLM_COREFERENCE),
                    simple_ellipsis=result.get(SIMPLE_ELLIPSIS),
                    llm_ellipsis=result.get(LLM_ELLIPSIS),
                    errors=result.get("errors", []),
                    cache_key=result.get("cache_key"),
                    is_completed=result.get("is_completed", len(result.get("errors", [])) == 0)
                )
                
                # Логируем результат в зависимости от наличия ошибок
                if has_errors:
                    logger.error(f"❌ Обработка фрагмента {fragment_id} завершена С ОШИБКАМИ")
                else:
                    logger.info(f"✅ Обработка фрагмента {fragment_id} завершена успешно")
                
                return final_state
            else:
                # Если результат уже FragmentProcessingState
                logger.info(f"Результат фрагмента - FragmentProcessingState. Завершен: {result.is_completed}")
                
                # Проверяем ошибки в FragmentProcessingState
                has_errors = bool(result.errors)
                if has_errors:
                    logger.error(f"Пайплайн фрагмента завершился с ошибками: {result.errors}")
                    result.is_completed = False
                
                # Логируем результат в зависимости от наличия ошибок
                if has_errors:
                    logger.error(f"❌ Обработка фрагмента {fragment_id} завершена С ОШИБКАМИ")
                else:
                    logger.info(f"✅ Обработка фрагмента {fragment_id} завершена успешно")
                
                return result
            
        except Exception as e:
            logger.exception(f"Ошибка обработки фрагмента {fragment_id}: {e}")
            initial_state.errors.append(str(e))
            initial_state.is_completed = False
            logger.error(f"❌ Обработка фрагмента {fragment_id} завершена С ОШИБКАМИ (исключение)")
            return initial_state


class ParallelFragmentProcessor:
    """Процессор для параллельной обработки всех фрагментов документа"""
    
    def __init__(self):
        self.fragment_pipeline = FragmentProcessingPipeline()
    
    async def process_all_fragments(self, topic_fragments: Dict[str, Any], document_id: str, document_text: str = None) -> FragmentProcessingResult:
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
        
        # Проверяем кэш результатов обработки фрагментов
        cached_result = None
        should_use_cache = False
        
        # Если указан force_restart_from_stage, то не используем кэш фрагментов
        if force_restart_from_stage:
            logger.info(f"Принудительный перезапуск с этапа {force_restart_from_stage} - не используем кэш фрагментов")
            
            # Определяем, какие этапы нужно пропустить
            all_stages_to_skip = self.fragment_pipeline._get_stages_to_skip(force_restart_from_stage)
            
            # Фильтруем только этапы обработки фрагментов из общего списка пропускаемых
            fragment_stages_to_skip = [stage for stage in all_stages_to_skip if stage in FRAGMENT_STAGES]
            
            if fragment_stages_to_skip:
                logger.info(f"Пропускаем этапы обработки фрагментов: {', '.join(fragment_stages_to_skip)}")
            else:
                logger.info("Начинаем с первого подэтапа - выполняем все включенные подэтапы")
            
            # Извлекаем фрагменты без использования кэшированных номеров
            self._extract_fragments(topic_fragments, all_fragments)
        else:
            # Кэширование происходит на уровне отдельных этапов фрагментов
            # Здесь просто извлекаем фрагменты для обработки
            self._extract_fragments(topic_fragments, all_fragments)
        
        # logger.info(f"Найдено {len(all_fragments)} фрагментов для обработки")
        
        # Создаем задачи для параллельной обработки
        tasks = []
        stages_to_skip = []
        if force_restart_from_stage:
            # Получаем все этапы для пропуска и фильтруем только этапы фрагментов
            all_stages_to_skip = self.fragment_pipeline._get_stages_to_skip(force_restart_from_stage)
            stages_to_skip = [stage for stage in all_stages_to_skip if stage in FRAGMENT_STAGES]
        
        for fragment_data in all_fragments:
            # Проверяем, нужно ли обрабатывать этот фрагмент
            if self._should_process_fragment(fragment_data, debug_fragment_config):
                # Передаем информацию о пропускаемых этапах
                task = self.fragment_pipeline.process_fragment(fragment_data, document_id, stages_to_skip)
                tasks.append(task)
            else:
                # logger.info(f"Пропускаем фрагмент {fragment_data.get('fragment_number', 'unknown')} (не в зоне отладки)")
                pass
        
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
                    if hasattr(result, 'errors') and result.errors:
                      failed_count += 1
                      # Добавляем ошибки из фрагмента
                      for error in result.errors:
                          errors.append(f"Фрагмент {i}: {error}")
            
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
            
            # Кэширование происходит на уровне отдельных этапов фрагментов
            # Общий результат не сохраняем в кэш
            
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
        if debug_fragment_config.get("global_fragment_number") is not None:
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
        # Проверяем сквозной номер фрагмента
        global_fragment_number = fragment_data.get("global_fragment_number")
        fragment_number = fragment_data.get("fragment_number")
        
        # Если указан global_fragment_number в конфигурации, то отладка включена
        if debug_fragment_config.get("global_fragment_number") is not None:
            if global_fragment_number != debug_fragment_config.get("global_fragment_number"):
                return False
        
        logger.info(f"Фрагмент {fragment_number} (глобальный №{global_fragment_number}) соответствует критериям отладки")
        return True
    
    def _extract_fragments(self, data: Any, fragments: List[Dict[str, Any]], path: str = "", use_cached_numbers: bool = False, cached_fragments: List[Dict[str, Any]] = None):
        """Рекурсивно извлекает все фрагменты из структуры документа"""
        # Счетчик для сквозной нумерации фрагментов
        global_fragment_counter = [0]  # Используем список для изменения в замыкании
        
        # Если используем кэшированные номера, создаем словарь для поиска
        cached_fragment_map = {}
        if use_cached_numbers and cached_fragments:
            for cached_fragment in cached_fragments:
                content = cached_fragment.get('content', '')
                if content:
                    cached_fragment_map[content] = cached_fragment
        
        def extract_recursive(data: Any, path: str = ""):
            if isinstance(data, dict):
                # Проверяем, есть ли фрагменты в текущем уровне
                if "fragments" in data and isinstance(data["fragments"], list):
                    # Найден массив фрагментов
                    for fragment in data["fragments"]:
                        if isinstance(fragment, dict) and "content" in fragment:
                            # Добавляем сквозной номер фрагмента
                            global_fragment_counter[0] += 1
                            
                            # Если используем кэшированные номера, ищем соответствующий фрагмент
                            if use_cached_numbers and fragment.get('content') in cached_fragment_map:
                                cached_fragment = cached_fragment_map[fragment.get('content')]
                                fragment["global_fragment_number"] = cached_fragment.get('global_fragment_number', global_fragment_counter[0])
                                fragment["fragment_number"] = cached_fragment.get('fragment_number', global_fragment_counter[0])
                                logger.debug(f"Используем кэшированный номер фрагмента: {fragment['global_fragment_number']}")
                            else:
                                fragment["global_fragment_number"] = global_fragment_counter[0]
                            
                            # Добавляем информацию о секции, если есть
                            if "section_number" in data:
                                fragment["section_number"] = data["section_number"]
                            if "section_title" in data:
                                fragment["section_title"] = data["section_title"]
                            if "subsection_number" in data:
                                fragment["subsection_number"] = data["subsection_number"]
                            if "subsection_title" in data:
                                fragment["subsection_title"] = data["subsection_title"]
                            
                            fragments.append(fragment)
                            # logger.debug(f"Найден фрагмент {fragment.get('fragment_number', 'unknown')} (глобальный №{fragment['global_fragment_number']}) в {path}")
                
                # Рекурсивно обрабатываем все значения
                for key, value in data.items():
                    extract_recursive(value, f"{path}.{key}" if path else key)
            elif isinstance(data, list):
                # Обрабатываем каждый элемент списка
                for i, item in enumerate(data):
                    extract_recursive(item, f"{path}[{i}]" if path else f"[{i}]")
        
        # Запускаем рекурсивное извлечение
        extract_recursive(data, path)


# Глобальный экземпляр процессора фрагментов
fragment_processor = ParallelFragmentProcessor()

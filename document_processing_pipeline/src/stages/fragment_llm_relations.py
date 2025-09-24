"""
Этап определения отношений между сущностями с помощью LLM
"""

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState,
    FragmentProcessingStage,
    RelationsResult,
    EntityBuilderResult
)
from .fragment_base import BaseFragmentStage
from backends.base_backend import BaseBackend
from config import config


class FragmentLLMRelationsStage(BaseFragmentStage):
    """Этап определения отношений между сущностями с помощью LLM"""

    def __init__(self, llm_backend: Optional[BaseBackend] = None):
        super().__init__(FragmentProcessingStage.LLM_RELATIONS)
        self.llm_backend = llm_backend
        self._prompt_template_cache = None  # Cache for prompt template

    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Обрабатывает фрагмент для определения отношений между сущностями"""
        self._log_stage_start(state)

        # Проверяем, нужно ли пропустить этот этап
        if self.stage_name in state.stages_to_skip:
            state.current_stage = self.stage_name
            self._log_stage_end(state, success=True)
            return state

        # Проверяем force_restart
        self._check_and_set_force_restart(state)

        # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
        if state.force_restart:
            self._load_previous_stages_from_cache(state)

        # Определяем ключ кэша
        cache_key = f"{self.stage_name.value}:{state.document_id}:{state.global_fragment_number}"

        # Проверяем кэш (метод _load_from_cache уже учитывает флаг force_restart)
        cached_result = self._load_from_cache(state, cache_key)
        if cached_result:
            state.llm_relations = RelationsResult(**cached_result)
            state.current_stage = self.stage_name
            self._log_stage_end(state, success=True)
            return state

        try:
            logger.info(f"🚀 Начало этапа {self.stage_name} для фрагмента {state.fragment_id}")

            # Получаем конфигурацию
            pipeline_config = config.get_config()
            relations_config = pipeline_config.get('pipeline', {}).get(self.stage_name, {})
            relation_types = relations_config.get('relation_types', [])
            min_confidence = relations_config.get('min_confidence', 0.7)
            max_relations_per_entity = relations_config.get('max_relations_per_entity', 5)

            if not relation_types:
                logger.warning("Список типов отношений не найден в конфигурации")
                result = RelationsResult(
                    errors=["Список типов отношений не найден в конфигурации"]
                )
                state.llm_relations = result
                state.current_stage = self.stage_name
                self._log_stage_end(state, success=False)
                return state

            # Получаем сущности из entity_builder
            entities_data = getattr(state.entity_builder, 'entities', [])
            if not entities_data:
                logger.info("Нет сущностей для обработки отношений")
                result = RelationsResult()
                state.llm_relations = result
                state.current_stage = self.stage_name
                self._log_stage_end(state, success=True)
                return state

            logger.info(f"Найдено {len(entities_data)} сущностей для анализа отношений")

            # Создаем промпт для LLM
            prompt = self._create_relations_prompt(state.content, entities_data)

            # Вызываем LLM
            llm_response_content = await self._call_llm(prompt)

            # Парсим ответ LLM
            relations_result = self._parse_llm_response(llm_response_content, entities_data)

            # Создаем результат
            result = RelationsResult(
                parents=relations_result.get('parents', {}),
                classes=relations_result.get('classes', {}),
                parameters=relations_result.get('parameters', {}),
                relations_found=sum(len(v) for d in relations_result.values() for v in d.values()),
                errors=[]
            )

            # Сохраняем результат
            state.llm_relations = result
            state.current_stage = self.stage_name

            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result.dict())

            self._log_stage_end(state, success=True)
            logger.info(f"LLM анализ отношений завершен: найдено {result.relations_found} отношений")

            return state

        except Exception as e:
            logger.exception(f"Ошибка в этапе {self.stage_name}: {e}")
            state.errors.append(f"Ошибка в этапе {self.stage_name}: {str(e)}")
            result = RelationsResult(
                errors=[f"Ошибка в этапе {self.stage_name}: {str(e)}"]
            )
            state.llm_relations = result
            state.current_stage = self.stage_name
            self._log_stage_end(state, success=False)
            return state

    def _create_relations_prompt(self, text: str, entities: List[Dict]) -> str:
        """Создает промпт для LLM анализа отношений между сущностями"""
        
        # Форматируем список сущностей
        entities_text = ""
        for entity in entities:
            entity_id = entity.get('entity_id', '')
            entity_text = entity.get('text', '')
            entity_type = entity.get('type', '')
            entities_text += f"  - ID: {entity_id}, Текст: \"{entity_text}\", Тип: {entity_type}\n"
        
        # Загружаем шаблон промпта из файла
        prompt_template = self._load_prompt_template()
        
        # Заполняем шаблон данными с использованием replace (как в образце)
        prompt = prompt_template.replace('{{text}}', text)
        prompt = prompt.replace('{{entities_text}}', entities_text)
        
        return prompt

    def _load_prompt_template(self) -> str:
        """Загружает шаблон промпта из файла с кэшированием"""
        # Используем кэш, если промпт уже загружен
        if self._prompt_template_cache is not None:
            return self._prompt_template_cache
        
        # Определяем путь к файлу промпта
        current_dir = Path(__file__).parent.parent.parent
        prompt_json_file = current_dir / "prompts" / "prompt_llm_relations.json5"
        
        # Загружаем из JSON файла
        if not prompt_json_file.exists():
            raise FileNotFoundError(f"Файл промпта не найден: {prompt_json_file}")
        
        import json5
        with open(prompt_json_file, 'r', encoding='utf-8') as f:
            prompt_data = json5.load(f)
        
        template = prompt_data.get('prompt_template', '')
        if not template:
            raise ValueError(f"Поле 'prompt_template' не найдено или пустое в файле: {prompt_json_file}")
        
        logger.debug(f"Промпт загружен из JSON файла: {prompt_json_file}")
        self._prompt_template_cache = template
        return template

    async def _call_llm(self, prompt: str) -> str:
        """Вызывает LLM для анализа отношений между сущностями"""
        try:
            if not self.llm_backend:
                raise Exception("LLM бэкенд не инициализирован")

            response_data = await self.llm_backend.generate_single(prompt)

            if response_data.get('success'):
                response = response_data.get('content', '')
                logger.debug(f"LLM ответ для отношений: {response[:200]}...")
                return response
            else:
                error = response_data.get('error', 'Неизвестная ошибка')
                raise Exception(f"LLM вернул ошибку: {error}")

        except Exception as e:
            logger.exception(f"Ошибка вызова LLM для анализа отношений: {e}")
            raise

    def _parse_llm_response(self, response: str, entities: List[Dict]) -> Dict[str, Any]:
        """Парсит ответ LLM и извлекает отношения между сущностями"""
        try:
            # Извлекаем JSON из ответа
            json_pattern = r'\{.*\}'
            json_match = re.search(json_pattern, response, re.DOTALL)
            if not json_match:
                raise ValueError("JSON не найден в ответе LLM")

            json_str = json_match.group(0)
            data = json.loads(json_str)

            # Валидация entity_id
            valid_entity_ids = {entity.get('entity_id') for entity in entities if entity.get('entity_id')}

            def validate_relations(relations_dict: Dict[str, List[str]]) -> Dict[str, List[str]]:
                validated = {}
                for parent_id, children_ids in relations_dict.items():
                    if parent_id in valid_entity_ids:
                        validated_children = [
                            child_id for child_id in children_ids
                            if child_id in valid_entity_ids and child_id != parent_id  # Исключаем самореференцию
                        ]
                        if validated_children:
                            validated[parent_id] = validated_children
                return validated

            parsed_parents = validate_relations(data.get('parents', {}))
            parsed_classes = validate_relations(data.get('classes', {}))
            parsed_parameters = validate_relations(data.get('parameters', {}))

            logger.info(f"Извлечено отношений: "
                        f"родительских={len(parsed_parents)}, "
                        f"классовых={len(parsed_classes)}, "
                        f"параметрических={len(parsed_parameters)}")

            return {
                "parents": parsed_parents,
                "classes": parsed_classes,
                "parameters": parsed_parameters
            }

        except Exception as e:
            logger.exception(f"Ошибка парсинга ответа LLM для отношений: {e}")
            return {
                "parents": {},
                "classes": {},
                "parameters": {}
            }

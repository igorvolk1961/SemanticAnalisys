"""
Этап расширения NER категорий с помощью LLM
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
    NERExtensionResult
)
from .fragment_base import BaseFragmentStage
from backends.base_backend import BaseBackend
from config import config


class FragmentLLMNERExtensionStage(BaseFragmentStage):
    """Этап расширения NER категорий сущностей с помощью LLM"""
    
    def __init__(self, llm_backend: Optional[BaseBackend] = None):
        super().__init__(FragmentProcessingStage.LLM_NER_EXTENSION)
        self.llm_backend = llm_backend
        
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Обрабатывает фрагмент для расширения NER категорий"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "llm_ner_extension" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        # Проверяем force_restart
        self._check_and_set_force_restart(state)
        
        # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
        if state.force_restart:
            self._load_previous_stages_from_cache(state)
        
        # Определяем ключ кэша
        cache_key = f"llm_ner_extension:{state.document_id}:{state.global_fragment_number}"
        
        # Проверяем кэш (метод _load_from_cache уже учитывает флаг force_restart)
        cached_result = self._load_from_cache(state, cache_key)
        if cached_result:
            state.llm_ner_extension = NERExtensionResult(**cached_result)
            state.current_stage = self.stage_name
            self._log_stage_end(state)
            return state
        
        try:
            logger.info(f"🚀 Начало этапа {self.stage_name} для фрагмента {state.fragment_id}")
            
            # Получаем конфигурацию
            pipeline_config = config.get_config()
            ner_config = pipeline_config.get('pipeline', {}).get('llm_ner_extension', {})
            categories = ner_config.get('categories', [])
            
            if not categories:
                logger.warning("Список NER категорий не найден в конфигурации")
                result = NERExtensionResult(
                    entities=[],
                    categories_applied=0,
                    errors=["Список NER категорий не найден в конфигурации"]
                )
                state.llm_ner_extension = result
                state.current_stage = self.stage_name
                return state
            
            # Получаем сущности из entity_builder
            entities = getattr(state.entity_builder, 'entities', [])
            if not entities:
                logger.info("Нет сущностей для обработки")
                result = NERExtensionResult(
                    entities=[],
                    categories_applied=0,
                    errors=[]
                )
                state.llm_ner_extension = result
                state.current_stage = self.stage_name
                return state
            
            # Фильтруем сущности: только именные группы без NER категорий
            entities_to_process = []
            for entity in entities:
                entity_type = entity.get('type', '')
                ner_categories = entity.get('ner_categories', set())
                
                # Только именные группы без NER категорий
                if entity_type == 'Noun Group' and not ner_categories:
                    entities_to_process.append(entity)
            
            if not entities_to_process:
                logger.info("Нет именных групп без NER категорий для обработки")
                result = NERExtensionResult(
                    entities=entities,
                    categories_applied=0,
                    errors=[]
                )
                state.llm_ner_extension = result
                state.current_stage = self.stage_name
                return state
            
            logger.info(f"Найдено {len(entities_to_process)} сущностей для NER расширения")
            
            # Создаем промпт для LLM
            prompt = self._create_ner_prompt(entities_to_process, categories)
            
            # Вызываем LLM
            llm_response = await self._call_llm(prompt)
            
            # Парсим ответ LLM
            extended_entities = self._parse_llm_response(llm_response, entities_to_process)
            
            # Обновляем исходные сущности
            updated_entities = self._update_entities_with_ner_categories(entities, extended_entities)
            
            # Создаем результат
            result = NERExtensionResult(
                entities=updated_entities,
                categories_applied=len(extended_entities),
                errors=[]
            )
            
            # Сохраняем результат
            state.llm_ner_extension = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result.dict())
            
            self._log_stage_end(state)
            logger.info(f"LLM NER расширение завершено: применено к {result.categories_applied} сущностям")
            
            return state
            
        except Exception as e:
            logger.exception(f"Ошибка в этапе {self.stage_name}: {e}")
            state.errors.append(f"Ошибка в этапе {self.stage_name}: {str(e)}")
            result = NERExtensionResult(
                entities=getattr(state.entity_builder, 'entities', []),
                categories_applied=0,
                errors=[f"Ошибка в этапе {self.stage_name}: {str(e)}"]
            )
            state.llm_ner_extension = result
            state.current_stage = self.stage_name
            return state
    
    def _create_ner_prompt(self, entities: List[Dict], categories: List[str]) -> str:
        """Создает промпт для LLM классификации NER категорий"""
        
        # Форматируем список сущностей
        entities_text = ""
        for entity in entities:
            entities_text += f"  - ID: {entity.get('entity_id', '')}, Текст: \"{entity.get('text', '')}\"\n"
        
        # Форматируем список категорий
        categories_text = ", ".join([f'"{cat}"' for cat in categories])
        
        prompt = f"""Ты — лингвистический аналитик, специализирующийся на классификации технических объектов.

Твоя задача — определить тип объекта для каждой сущности из предложенного списка.

Доступные категории: {categories_text}

Сущности для классификации:
{entities_text}

Правила:
1. Анализируй ТОЛЬКО предоставленные сущности. НЕ добавляй новые!
2. Каждая сущность может иметь несколько категорий (например, "танк" — это и "Вооружение", и "Транспортные средства")
3. Если сущность не подходит ни под одну категорию, используй "Другое"
4. Будь точным в определении категорий
5. Учитывай контекст и специфику технических документов

Формат ответа (JSON):
{{
  "entities": [
    {{"entity_id": "e_1", "categories": ["Оборудование"]}},
    {{"entity_id": "e_2", "categories": ["Вооружение", "Транспортные средства"]}}
  ]
}}"""
        
        return prompt
    
    async def _call_llm(self, prompt: str) -> str:
        """Вызывает LLM для классификации NER категорий"""
        try:
            if not self.llm_backend:
                raise Exception("LLM бэкенд не инициализирован")
            
            # Вызываем LLM
            response_data = await self.llm_backend.generate_single(prompt)
            
            if response_data.get('success'):
                response = response_data.get('content', '')
                logger.debug(f"LLM ответ для NER расширения: {response[:200]}...")
                return response
            else:
                error = response_data.get('error', 'Неизвестная ошибка')
                raise Exception(f"LLM вернул ошибку: {error}")
            
        except Exception as e:
            logger.exception(f"Ошибка вызова LLM для NER расширения: {e}")
            raise
    
    def _parse_llm_response(self, response: str, entities: List[Dict]) -> Dict[str, List[str]]:
        """Парсит ответ LLM и извлекает категории для сущностей"""
        try:
            # Извлекаем JSON из ответа
            json_pattern = r'\{.*\}'
            json_match = re.search(json_pattern, response, re.DOTALL)
            if not json_match:
                raise ValueError("JSON не найден в ответе LLM")
            
            json_str = json_match.group(0)
            data = json.loads(json_str)
            
            # Преобразуем в словарь entity_id -> categories
            result = {}
            for item in data.get('entities', []):
                entity_id = item.get('entity_id')
                categories = item.get('categories', [])
                if entity_id and categories:
                    result[entity_id] = categories
            
            logger.info(f"Извлечено {len(result)} классификаций из ответа LLM")
            return result
            
        except Exception as e:
            logger.exception(f"Ошибка парсинга ответа LLM: {e}")
            return {}
    
    def _update_entities_with_ner_categories(self, entities: List[Dict], 
                                           extended_entities: Dict[str, List[str]]) -> List[Dict]:
        """Обновляет сущности новыми NER категориями"""
        updated_entities = []
        categories_applied = 0
        
        for entity in entities:
            entity_id = entity.get('entity_id', '')
            
            # Копируем сущность
            updated_entity = entity.copy()
            
            # Если есть новые категории для этой сущности
            if entity_id in extended_entities:
                new_categories = extended_entities[entity_id]
                
                # Получаем существующие категории или создаем новый set
                existing_categories = updated_entity.get('ner_categories', set())
                if not isinstance(existing_categories, set):
                    existing_categories = set()
                
                # Добавляем новые категории
                existing_categories.update(new_categories)
                updated_entity['ner_categories'] = existing_categories
                
                categories_applied += 1
                logger.debug(f"Сущность {entity_id} получила категории: {new_categories}")
            
            updated_entities.append(updated_entity)
        
        logger.info(f"Обновлено {categories_applied} сущностей с новыми NER категориями")
        return updated_entities

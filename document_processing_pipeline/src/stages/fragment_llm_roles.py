"""
Этап 15: LLM для уточнения ролей участников действий
"""

import sys
from pathlib import Path
from loguru import logger
from typing import List, Dict, Optional, Any

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    RoleExtractionResult
)
from .fragment_base import BaseFragmentStage
from utils.linguistic_analysis_utils import get_linguistic_analysis
from backends.base import create_backend
from config import config


class FragmentLLMRolesStage(BaseFragmentStage):
    """Этап уточнения ролей участников действий с помощью LLM"""

    def __init__(self, llm_backend=None):
        super().__init__(FragmentProcessingStage.LLM_ROLES)
        self.llm_backend = llm_backend

    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Уточнение ролей участников действий с помощью LLM"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "llm_roles" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        # Проверяем и устанавливаем флаг force_restart
        self._check_and_set_force_restart(state)
        
        # Определяем ключ кэша
        cache_key = f"llm_roles:{state.document_id}:{state.global_fragment_number}"
        
        # Проверяем кэш
        cached_result = self._load_from_cache(state, cache_key)
        if cached_result:
            state.llm_roles = RoleExtractionResult(**cached_result)
            state.current_stage = self.stage_name
            self._log_stage_end(state)
            return state

        # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
        if state.force_restart:
            self._load_previous_stages_from_cache(state)

        try:
            # Создаем LLM бэкенд, если не передан
            if not self.llm_backend:
                backend_config = config.get_llm_config()
                self.llm_backend = create_backend(backend_config)
            
            # Получаем данные предыдущих этапов
            linguistic_analysis = get_linguistic_analysis(state)
            
            if not state.rule_based_roles or not state.rule_based_roles.entities:
                logger.warning("Нет данных о ролях для LLM анализа")
                state.llm_roles = RoleExtractionResult(entities=[], needs_llm_resolution=False)
                state.current_stage = self.stage_name
                return state

            # Получаем действия из entity_builder
            if not state.entity_builder or not state.entity_builder.actions:
                logger.warning("Нет действий для анализа ролей")
                state.llm_roles = RoleExtractionResult(entities=[], needs_llm_resolution=False)
                state.current_stage = self.stage_name
                return state


            # Обрабатываем каждое действие
            updated_entities = []
            processed_entity_ids = set()  # Отслеживаем обработанные сущности
            
            for action in state.entity_builder.actions:
                logger.debug(f"Анализируем роли для действия: {action.get('text', '')}")
                
                # Находим сущности, связанные с этим действием
                action_entities = self._get_entities_for_action(action, state.rule_based_roles.entities)
                
                if not action_entities:
                    continue
                
                # Фильтруем сущности, которые еще не обработаны
                unprocessed_entities = [e for e in action_entities if e.get('id') not in processed_entity_ids]
                
                if not unprocessed_entities:
                    continue
                
                # Формируем промпт для LLM
                prompt = self._create_roles_prompt(
                    text=state.content,
                    action=action,
                    entities=unprocessed_entities
                )
                
                # Вызываем LLM
                response_data = await self.llm_backend.generate_single(prompt)
                llm_response = response_data.get('content', '') if response_data.get('success') else ''
                
                # Парсим ответ LLM
                updated_action_entities = self._parse_llm_response(llm_response, unprocessed_entities)
                updated_entities.extend(updated_action_entities)
                
                # Отмечаем сущности как обработанные
                for entity in unprocessed_entities:
                    processed_entity_ids.add(entity.get('id'))
            
            # Добавляем сущности, которые не были обработаны (не связаны с действиями)
            for entity in state.rule_based_roles.entities:
                if entity.get('id') not in processed_entity_ids:
                    updated_entities.append(entity)
            
            # Создаем результат
            result = RoleExtractionResult(
                entities=updated_entities,
                needs_llm_resolution=False  # LLM уже выполнил разрешение
            )
            
            # Сохраняем результат
            state.llm_roles = result
            state.current_stage = self.stage_name
            
            # Сохраняем результат в кэш
            self._save_to_cache(state, cache_key, result.dict())
            
            logger.info("✅ LLM анализ ролей завершен")
            
        except Exception as e:
            self._handle_error(state, e)
        
        self._log_stage_end(state)
        return state

    def _get_entities_for_action(self, action: Dict, entities: List[Dict]) -> List[Dict]:
        """Находит сущности, связанные с конкретным действием"""
        action_entities = []
        action_id = action.get('id')
        
        if not action_id:
            return action_entities
        
        for entity in entities:
            # Проверяем, связана ли сущность с этим действием
            entity_action_id = entity.get('action_id')
            if entity_action_id == action_id:
                action_entities.append(entity)
        
        return action_entities

    def _create_roles_prompt(self, text: str, action: Dict, entities: List[Dict]) -> str:
        """Создает промпт для анализа ролей"""
        
        # Формируем список сущностей с их ролями
        entities_info = []
        for entity in entities:
            entity_roles = []
            for role in entity.get('roles', []):
                if role.get('action_id') == action.get('id'):
                    entity_roles.append(role.get('role', 'неопределено'))
            
            entities_info.append({
                'id': entity.get('id'),
                'text': entity.get('text', ''),
                'roles': entity_roles
            })
        
        prompt = f"""
Анализ ролей участников действия

Текст фрагмента: {text}

Действие: {action.get('text', '')}

Сущности-кандидаты на роли:
{self._format_entities_for_prompt(entities_info)}

Задачи:
1. Для каждой сущности определить, является ли она участником данного действия
2. Если да - определить правильную роль из предложенных или предложить новую
3. Если нет - определить, к какой другой сущности относится этот текст

Формат ответа (JSON):
{{
  "participants": [
    {{
      "entity_id": "id",
      "is_participant": true/false,
      "correct_role": "роль" или null,
      "suggested_role": "новая роль" или null,
      "reassigned_to_entity": "id другой сущности" или null
    }}
  ]
}}
"""
        return prompt

    def _format_entities_for_prompt(self, entities: List[Dict]) -> str:
        """Форматирует список сущностей для промпта"""
        formatted = []
        for entity in entities:
            roles_str = ", ".join(entity['roles']) if entity['roles'] else "нет ролей"
            formatted.append(f"- {entity['text']} (ID: {entity['id']}, роли: {roles_str})")
        return "\n".join(formatted)

    def _parse_llm_response(self, response: str, original_entities: List[Dict]) -> List[Dict]:
        """Парсит ответ LLM и обновляет сущности"""
        try:
            import json
            data = json.loads(response)
            
            updated_entities = []
            participants = data.get('participants', [])
            
            # Создаем словарь для быстрого поиска
            participants_by_id = {p['entity_id']: p for p in participants}
            
            for entity in original_entities:
                entity_id = entity.get('id')
                participant_info = participants_by_id.get(entity_id)
                
                if participant_info:
                    # Обновляем роли сущности
                    updated_entity = entity.copy()
                    
                    if participant_info.get('is_participant', False):
                        # Сущность является участником
                        correct_role = participant_info.get('correct_role')
                        suggested_role = participant_info.get('suggested_role')
                        
                        if correct_role:
                            # Обновляем существующую роль
                            updated_entity = self._update_entity_role(updated_entity, correct_role)
                        elif suggested_role:
                            # Добавляем новую роль
                            updated_entity = self._add_entity_role(updated_entity, suggested_role)
                    else:
                        # Сущность не является участником - удаляем роли для этого действия
                        updated_entity = self._remove_entity_roles_for_action(updated_entity, entity.get('action_id'))
                    
                    updated_entities.append(updated_entity)
                else:
                    # Если нет информации от LLM, оставляем как есть
                    updated_entities.append(entity)
            
            return updated_entities
            
        except Exception as e:
            logger.error(f"Ошибка парсинга ответа LLM: {e}")
            logger.debug(f"Ответ LLM: {response}")
            return original_entities

    def _update_entity_role(self, entity: Dict, new_role: str) -> Dict:
        """Обновляет роль сущности"""
        updated_entity = entity.copy()
        roles = updated_entity.get('roles', [])
        
        for role in roles:
            if role.get('action_id') == entity.get('action_id'):
                role['role'] = new_role
                break
        
        return updated_entity

    def _add_entity_role(self, entity: Dict, new_role: str) -> Dict:
        """Добавляет новую роль сущности"""
        updated_entity = entity.copy()
        roles = updated_entity.get('roles', [])
        
        roles.append({
            'action_id': entity.get('action_id'),
            'role': new_role,
            'confidence': 0.8  # Высокая уверенность для LLM
        })
        
        updated_entity['roles'] = roles
        return updated_entity

    def _remove_entity_roles_for_action(self, entity: Dict, action_id: str) -> Dict:
        """Удаляет роли сущности для конкретного действия"""
        updated_entity = entity.copy()
        roles = updated_entity.get('roles', [])
        
        # Фильтруем роли, оставляя только те, что не относятся к данному действию
        filtered_roles = [role for role in roles if role.get('action_id') != action_id]
        updated_entity['roles'] = filtered_roles
        
        return updated_entity

"""
Этап 15: LLM для уточнения ролей участников действий
"""

import sys
import json5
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
                
                # Получаем предложения из лингвистического анализа
                linguistic_analysis = get_linguistic_analysis(state)
                sentences = linguistic_analysis.sentences
                
                # Собираем текст из предложений
                text_from_sentences = " ".join([sentence.get('text', '') for sentence in sentences])
                
                # Формируем промпт для LLM
                prompt = self._create_roles_prompt(
                    text=text_from_sentences,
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
        """Создает промпт для анализа ролей из файла"""
        
        # Загружаем шаблон промпта как текст
        prompt_file_path = Path(__file__).parent.parent.parent / "prompts" / "prompt_analyze_roles.json5"
        
        with open(prompt_file_path, 'r', encoding='utf-8') as f:
            template_text = f.read()
        
        # Формируем список сущностей с их ролями
        entities_info = []
        for entity in entities:
            entity_roles = []
            if entity.get('role'):
                entity_roles.append(entity.get('role'))
            else:
                for role in entity.get('possible_roles', []):
                    entity_roles.append(role)
            
            entities_info.append({
                'id': entity.get('id'),
                'text': entity.get('text', ''),
                'possible_roles': entity_roles
            })
        
        # Делаем замены в тексте шаблона (безопасная замена)
        entities_text = self._format_entities_for_prompt(entities_info)
        action_text = action.get('text', '')
        
        # Безопасная замена - только наши плейсхолдеры
        prompt = template_text.replace('{text}', text)
        prompt = prompt.replace('{action}', action_text)
        prompt = prompt.replace('{entities}', entities_text)
        
        return prompt
    

    def _format_entities_for_prompt(self, entities: List[Dict]) -> str:
        """Форматирует список сущностей для промпта"""
        formatted = []
        for entity in entities:
            roles_str = ", ".join(entity['possible_roles']) if entity['possible_roles'] else ""
            formatted.append(f"- {entity['text']} (ID: {entity['id']}, роли: {roles_str})")
        return "\n".join(formatted)

    def _parse_llm_response(self, response: str, original_entities: List[Dict]) -> List[Dict]:
        """Парсит ответ LLM и обновляет сущности"""
        try:
            import json
            import re
            
            # Извлекаем JSON из ответа с помощью regex
            json_pattern = r'\{.*\}'
            json_match = re.search(json_pattern, response, re.DOTALL)
            
            if not json_match:
                raise ValueError("JSON не найден в ответе LLM")
            
            json_str = json_match.group(0)
            data = json.loads(json_str)
            logger.debug(f"Распарсенный JSON от LLM: {data}")
            
            updated_entities = []
            participants = data.get('participants', [])
            
            # Создаем словарь для быстрого поиска
            participants_by_id = {p['entity_id']: p for p in participants}
            
            for entity in original_entities:
                entity_id = entity.get('id')
                participant_info = participants_by_id.get(entity_id)
                
                # Проверяем, имеет ли сущность точную роль от правил
                possible_roles = entity.get('possible_roles', [])
                has_exact_role = len(possible_roles) == 1
                
                if has_exact_role:
                    # Игнорируем результат LLM, оставляем роль от правил
                    updated_entity = entity.copy()
                    updated_entity["role"] = possible_roles[0]
                    updated_entity["confidence"] = 1.0  # Высокая уверенность для правил
                    # Удаляем possible_roles, так как роль теперь точная
                    if 'possible_roles' in updated_entity:
                        del updated_entity['possible_roles']
                    updated_entities.append(updated_entity)
                elif participant_info:
                    if participant_info.get('is_participant', False):
                        # Сущность является участником - обновляем роль
                        updated_entity = entity.copy()
                        
                        # Удаляем поле possible_roles, так как теперь у нас есть точная роль
                        if 'possible_roles' in updated_entity:
                            del updated_entity['possible_roles']
                        
                        correct_role = participant_info.get('correct_role')
                        suggested_role = participant_info.get('suggested_role')
                        confidence = participant_info.get('confidence')
                                      
                        if correct_role:
                            updated_entity["role"] = correct_role
                        elif suggested_role:
                            updated_entity["role"] = suggested_role
                        updated_entity["confidence"] = confidence
                        
                        updated_entities.append(updated_entity)
                    else:
                        # Сущность не является участником - переназначаем к другой сущности
                        reassigned_to_entity = participant_info.get('reassigned_to_entity')
                        if reassigned_to_entity:
                            self._merge_entity_tokens(entity, reassigned_to_entity, updated_entities)
                        # Удаляем сущность из списка (не добавляем в updated_entities)
                else:
                    # Если нет информации от LLM, оставляем как есть
                    updated_entities.append(entity)
            
            return updated_entities
            
        except Exception as e:
            logger.error(f"Ошибка парсинга ответа LLM: {e}")
            logger.debug(f"Ответ LLM: {response}")
            return original_entities

    def _merge_entity_tokens(self, source_entity: Dict, target_entity_id: str, updated_entities: List[Dict]) -> None:
        """Объединяет токены сущности с целевой сущностью"""
        # Найдем целевую сущность
        target_entity = None
        for e in updated_entities:
            if e.get('id') == target_entity_id:
                target_entity = e
                break
        
        if target_entity:
            # Объединяем токены
            source_tokens = source_entity.get('tokens', [])
            target_tokens = target_entity.get('tokens', [])
            
            # Объединяем и сортируем по позиции
            all_tokens = source_tokens + target_tokens
            all_tokens.sort(key=lambda t: t.get('start', 0))
            
            # Обновляем токены и текст целевой сущности
            target_entity['tokens'] = all_tokens
            target_entity['text'] = ''.join([t.get('text', '') for t in all_tokens])

    def _remove_entity_roles_for_action(self, entity: Dict, action_id: str) -> Dict:
        """Удаляет роли сущности для конкретного действия"""
        updated_entity = entity.copy()
        
        # Очищаем роли, так как сущность не участвует в действии
        updated_entity['possible_roles'] = []
        updated_entity['role'] = None
        
        return updated_entity

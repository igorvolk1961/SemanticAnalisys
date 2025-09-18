"""
Этап 13: Определение ролей участников действий по правилам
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
from utils.linguistic_analysis_utils import get_tokens, get_sentences
from config import config


class FragmentRuleBasedRolesStage(BaseFragmentStage):
    """Этап определения ролей участников действий по правилам"""

    def __init__(self):
        super().__init__(FragmentProcessingStage.RULE_BASED_ROLES)
        roles_config = config.get_rule_based_roles_config()
        self.preposition_roles = roles_config.get("preposition_roles", {})

    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Определение ролей участников действий по правилам"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "rule_based_roles" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        # Проверяем и устанавливаем флаг force_restart
        self._check_and_set_force_restart(state)
        
        # Определяем ключ кэша
        cache_key = f"rule_based_roles:{state.document_id}:{state.global_fragment_number}"
        
        # Проверяем кэш
        cached_result = self._load_from_cache(state, cache_key)
        if cached_result:
            state.rule_based_roles = RoleExtractionResult(**cached_result)
            state.current_stage = self.stage_name
            self._log_stage_end(state)
            return state
        
        # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
        if state.force_restart:
            self._load_previous_stages_from_cache(state)
        
        try:
            # Проверяем наличие необходимых данных
            if not state.entity_builder:
                logger.warning("Отсутствует результат этапа entity_builder")
                state.rule_based_roles = RoleExtractionResult(roles=[], needs_llm_resolution=False)
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state
            
            if not state.entity_builder.entities:
                logger.warning("Отсутствуют сущности в результате entity_builder")
                state.rule_based_roles = RoleExtractionResult(roles=[], needs_llm_resolution=False)
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state
            
            logger.info(f"Найдено {len(state.entity_builder.entities)} сущностей для анализа ролей")
            
            # Получаем токены и предложения
            tokens = get_tokens(state)
            sentences = get_sentences(state)
            
            # Определяем роли для всех сущностей
            roles = self._extract_roles(state.entity_builder.entities, tokens, sentences)
            
            # Определяем, нужна ли LLM обработка
            needs_llm_resolution = any(role.get("role") is None for role in roles)
            
            # Создаем результат
            result = RoleExtractionResult(
                roles=roles,
                needs_llm_resolution=needs_llm_resolution
            )
            
            # Сохраняем результат
            state.rule_based_roles = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result.dict())
            
            self._log_stage_end(state)
            return state
            
        except Exception as e:
            logger.error(f"Ошибка определения ролей: {e}")
            self._handle_error(state, e)
            return state

    def _extract_roles(self, entities: List[Dict], tokens: List[Dict], sentences: List[Dict]) -> List[Dict]:
        """Извлекает роли для всех сущностей"""
        roles = []
        
        for entity in entities:
            entity_id = entity.get("entity_id")
            entity_text = entity.get("text", "")
            entity_token_ids = entity.get("token_ids", [])
            
            # Находим токены сущности
            entity_tokens = self._find_entity_tokens(entity, tokens)
            
            if not entity_tokens:
                logger.warning(f"Не найдены токены для сущности {entity_id}: {entity_text}")
                continue
            
            # Определяем роли для каждого токена сущности
            for token in entity_tokens:
                # Находим связанное действие
                action_id = self._find_related_action(token, tokens, sentences)
                
                if not action_id:
                    continue
                
                # Определяем залог действия
                voice = self._determine_voice(action_id, tokens)
                
                # Определяем роль токена
                role_info = self._determine_role(token, action_id, voice)
                
                if role_info:
                    role_info.update({
                        "action_id": action_id,
                        "entity_id": entity_id,
                        "entity_text": entity_text
                    })
                    roles.append(role_info)
        
        return roles

    def _find_entity_tokens(self, entity: Dict, tokens: List[Dict]) -> List[Dict]:
        """Находит токены, принадлежащие сущности"""
        entity_tokens = []
        entity_token_ids = entity.get("token_ids", [])
        
        for token in tokens:
            token_id = f"t_{token.get('global_id', '')}"
            if token_id in entity_token_ids:
                entity_tokens.append(token)
        return entity_tokens

    def _find_related_action(self, token: Dict, tokens: List[Dict], sentences: List[Dict]) -> Optional[str]:
        """Находит действие, связанное с токеном"""
        # Ищем глагол в том же предложении
        sentence_id = token.get("sentence_id")
        
        for t in tokens:
            if (t.get("sentence_id") == sentence_id and 
                t.get("pos") == "VERB" and 
                t.get("dep") in ["root", "acl", "advcl"]):
                return f"a_{t.get('id', '')}"
        
        return None

    def _determine_voice(self, action_id: str, tokens: List[Dict]) -> str:
        """Определяет залог действия"""
        # Упрощенное определение залога
        # В реальной реализации нужно анализировать морфологию глагола
        for token in tokens:
            if f"a_{token.get('id', '')}" == action_id:
                # Проверяем наличие творительного падежа в предложении
                sentence_id = token.get("sentence_id")
                for t in tokens:
                    if (t.get("sentence_id") == sentence_id and 
                        t.get("case") == "ins" and 
                        t.get("dep") == "obl"):
                        return "passive"
                return "active"
        return "active"

    def _determine_role(self, token: Dict, action_id: str, voice: str) -> Optional[Dict]:
        """Определяет роль токена"""
        case = token.get("case")
        dep = token.get("dep")
        preposition = token.get("preposition")
        
        # 1. Гарантированные случаи по морфологии и залогу
        if voice == "active":
            if case == "nom" and dep == "nsubj":
                return {"role": "agent", "confidence": "high"}
            elif case == "acc" and dep == "obj":
                return {"role": "patient", "confidence": "high"}
        elif voice == "passive":
            if case == "ins" and dep == "obl":
                return {"role": "agent", "confidence": "high"}
            elif case == "nom" and dep == "nsubj":
                return {"role": "patient", "confidence": "high"}
        
        # 2. Поиск по предлогам
        if preposition and preposition in self.preposition_roles:
            if case in self.preposition_roles[preposition]:
                possible_roles = self.preposition_roles[preposition][case]
                confidence = "medium" if dep == "obl" else "low"
                return {
                    "role": None,
                    "possible_roles": possible_roles,
                    "confidence": confidence
                }
        
        # 3. Случай отсутствия предлога
        if not preposition or preposition == "":
            if case in self.preposition_roles.get(None, {}):
                possible_roles = self.preposition_roles[None][case]
                return {
                    "role": None,
                    "possible_roles": possible_roles,
                    "confidence": "low"
                }
        
        # 4. Если ничего не определили
        return {
            "role": None,
            "possible_roles": [],
            "confidence": "low"
        }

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
from utils.linguistic_analysis_utils import get_tokens, get_sentences, get_linguistic_analysis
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
            
            # Получаем индексы из лингвистического анализа
            linguistic_analysis = get_linguistic_analysis(state)
            tokens_by_global_id = linguistic_analysis.tokens_by_global_id
            
            # Обогащаем сущности ролями
            enriched_entities = self._extract_roles(state.entity_builder.entities, state.entity_builder.actions, tokens, sentences, tokens_by_global_id)
            
            # Определяем, нужна ли LLM обработка (есть ли сущности с неопределенными ролями)
            needs_llm_resolution = any(
                entity.get("role") is None for entity in enriched_entities
            )
            
            # Создаем результат с обогащенными сущностями
            result = RoleExtractionResult(
                entities=enriched_entities,  # Это обогащенные сущности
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

    def _extract_roles(self, entities: List[Dict], actions: List[Dict], tokens: List[Dict], sentences: List[Dict], tokens_by_global_id: Dict[int, Dict]) -> List[Dict]:
        """Обогащает сущности информацией о ролях"""
        enriched_entities = []
        
        for entity in entities:
            entity_id = entity.get("entity_id")
            entity_text = entity.get("text", "")
            root_token_id = entity.get("root_token_id", "")
            
            # Создаем копию сущности
            enriched_entity = entity.copy()
            
            # Находим корневой токен сущности
            root_token = None
            # Извлекаем числовой global_id из root_token_id (формат: "t_123")
            try:
                if root_token_id.startswith("t_"):
                    root_global_id_num = int(root_token_id[2:])
                    root_token = tokens_by_global_id.get(root_global_id_num)
            except (ValueError, IndexError):
                logger.warning(f"Не удалось извлечь global_id из '{root_token_id}'")
            
            if not root_token:
                logger.warning(f"Не найден корневой токен {root_token_id} для сущности {entity_id}: {entity_text}")
                enriched_entities.append(enriched_entity)
                continue
            
            # Находим связанное действие для корневого токена
            action_id = self._find_related_action(root_token, actions)
            
            if not action_id:
                enriched_entities.append(enriched_entity)
                continue
            
            # Добавляем action_id на уровень сущности
            enriched_entity["action_id"] = action_id
            
            # Определяем залог действия
            voice = self._determine_voice(action_id, tokens, tokens_by_global_id)
            
            # Определяем роль для корневого токена (роль сущности)
            role_info = self._determine_role(root_token, action_id, voice, tokens)
            
            logger.debug(f"Сущность {entity_id}: корневой токен '{root_token.get('text', '')}', case='{root_token.get('feats', {}).get('case', '')}', dep='{root_token.get('spacy_dep', '')}', voice='{voice}', role_info={role_info}")
            
            if role_info:
                # Добавляем информацию о роли на уровень сущности
                enriched_entity.update(role_info)
            
            enriched_entities.append(enriched_entity)
        
        return enriched_entities

    def _find_entity_tokens(self, entity: Dict, tokens: List[Dict], tokens_by_global_id: Dict[int, Dict]) -> List[Dict]:
        """Находит токены, принадлежащие сущности"""
        entity_tokens = []
        entity_token_ids = entity.get("token_ids", [])
        
        for token_id in entity_token_ids:
            # Извлекаем числовой global_id из token_id (формат: "t_123")
            try:
                if token_id.startswith("t_"):
                    global_id_num = int(token_id[2:])
                    token = tokens_by_global_id.get(global_id_num)
                    if token:
                        entity_tokens.append(token)
            except (ValueError, IndexError):
                logger.warning(f"Не удалось извлечь global_id из '{token_id}'")
        
        return entity_tokens

    def _find_related_action(self, token: Dict, actions: List[Dict]) -> Optional[str]:
        """Находит действие, связанное с токеном"""
        head_global_id = (token.get("spacy_head") + 1)
        head_id = f"t_{head_global_id}"
        
        if not head_id:
            return None
        
        # Ищем действие, у которого root_token_id совпадает с global_id токена
        for action in actions:
            action_root_token_id = action.get("root_token_id")
            if action_root_token_id == head_id:
                return action.get("id")
        
        return None

    def _determine_voice(self, action_id: str, tokens: List[Dict], tokens_by_global_id: Dict[int, Dict]) -> str:
        """Определяет залог действия"""
        # Извлекаем числовой global_id из action_id (формат: "a_123")
        try:
            if action_id.startswith("a_"):
                global_id_num = int(action_id[2:])
                token = tokens_by_global_id.get(global_id_num)
                if token:
                    # Используем атрибут voice токена
                    voice = token.get("voice", "").lower()
                    if voice in ["pass", "passive"]:
                        return "passive"
                    return "active"
        except (ValueError, IndexError):
            logger.warning(f"Не удалось извлечь global_id из '{action_id}'")
        
        return "active"

    def _find_preposition_for_token(self, token: Dict, tokens: List[Dict]) -> Optional[str]:
        """Находит предлог, связанный с токеном через синтаксические зависимости"""
        token_local_index = token.get("spacy_index", -1)
        
        # Ищем токены с зависимостью "case", которые указывают на наш токен
        for t in tokens:
            if (t.get("spacy_dep") == "case" and 
                t.get("spacy_head") == token_local_index and
                t.get("pos") == "ADP"):  # Предлог
                return t.get("text", "").lower()
        
        return None

    def _determine_role(self, token: Dict, action_id: str, voice: str, tokens: List[Dict]) -> Optional[Dict]:
        """Определяет роль токена"""
        # Извлекаем падеж из морфологических признаков (на английском)
        case = token.get("feats", {}).get("Case", "")
        
        dep = token.get("spacy_dep")
        
        # Находим предлог, связанный с этим токеном
        preposition = self._find_preposition_for_token(token, tokens)
        
        # 1. Гарантированные случаи по морфологии и залогу
        if voice == "active":
            # Подлежащее в активном залоге - это агент
            if case == "Nom" and dep in ["nsubj", "nsubj:pass"]:
                return {"role": "agent", "confidence": "high"}
            # Прямое дополнение в активном залоге - это пациент
            elif case == "Acc" and dep in ["obj", "dobj", "iobj"]:
                return {"role": "patient", "confidence": "high"}
        elif voice == "passive":
            # Творительный падеж в пассивном залоге - это агент
            if case == "Ins" and dep in ["obl", "obl:agent"]:
                return {"role": "agent", "confidence": "high"}
            # Подлежащее в пассивном залоге - это пациент
            elif case == "Nom" and dep in ["nsubj", "nsubj:pass"]:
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

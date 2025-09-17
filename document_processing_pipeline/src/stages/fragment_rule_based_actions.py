"""
Этап 8: Правила для действий-существительных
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
    ActionExtractionResult
)
from .fragment_base import BaseFragmentStage
from constants import RULE_BASED_ACTIONS


class FragmentRuleBasedActionsStage(BaseFragmentStage):
    """Этап извлечения действий-существительных по правилам"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.RULE_BASED_ACTIONS)
        
        # Суффиксы отглагольных существительных
        self.action_suffixes = [
            'ание', 'ение', 'ство', 'ация', 'тие', 'ка', 'ход'
        ]
        
        # Словарь действий (без суффиксов)
        self.action_dictionary = {
            'удар', 'атака', 'оборона', 'защита', 'обстрел', 
            'монтаж', 'демонтаж', 'ремонт', 'контроль', 'надзор'
        }
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Обработка фрагмента для извлечения действий-существительных"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "rule_based_actions" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        try:
            # Проверяем и устанавливаем флаг force_restart
            self._check_and_set_force_restart(state)
            
            # Определяем ключ кэша
            cache_key = f"rule_based_actions:{state.document_id}:{state.global_fragment_number}"
            
            # Проверяем кэш (метод _load_from_cache уже учитывает флаг force_restart)
            cached_result = self._load_from_cache(state, cache_key)
            if cached_result:
                state.rule_based_actions = ActionExtractionResult(**cached_result)
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state
            
            # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
            if state.force_restart:
                self._load_previous_stages_from_cache(state)
            
            # Извлекаем действия из токенов
            actions = self._extract_actions(state.linguistic_analysis)
            
            # Создаем результат
            result = ActionExtractionResult(
                actions=actions,
                action_types={},  # Типы не нужны
                confidence=0.8,
                method="rules"
            )
            
            # Сохраняем результат
            state.rule_based_actions = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result)
            
            self._log_stage_end(state)
            return state
            
        except Exception as e:
            self._handle_error(state, e)
            return state
    
    def _extract_actions(self, linguistic_analysis) -> List[Dict[str, Any]]:
        """Извлечение действий из лингвистического анализа"""
        actions = []
        
        if not linguistic_analysis or not hasattr(linguistic_analysis, 'tokens'):
            logger.warning("Лингвистический анализ недоступен, пропускаем извлечение действий")
            return actions
        
        tokens = linguistic_analysis.tokens
        if not tokens:
            logger.warning("Недостаточно данных лингвистического анализа")
            return actions
        
        # Обрабатываем каждый токен
        for i, token in enumerate(tokens):
            if self._is_action_token(token, tokens):
                # Добавляем признак is_action к токену
                token['is_action'] = True
                
                # Получаем slovnet_id токена
                slovnet_id = token.get('slovnet_id', str(i))
                
                # Создаем запись о действии
                action = {
                    "id": f"action_{len(actions) + 1}",  # Используем порядковый номер действий, а не токенов
                    "text": token.get('text', ''),
                    "lemma": token.get('lemma', ''),
                    "pos": token.get('pos', ''),
                    "start": token.get('spacy_start', 0),
                    "end": token.get('spacy_end', 0),
                    "slovnet_id": slovnet_id,  # Добавляем slovnet_id для отслеживания
                    "confidence": 0.8,
                    "method": "rules"
                }
                actions.append(action)
                
                logger.debug(f"Найдено действие: {action['text']} (slovnet_id: {slovnet_id}, позиция {action['start']}-{action['end']})")
        
        
        # logger.info(f"Найдено {len(actions)} уникальных действий-существительных")
        return actions
    
    def _is_action_token(self, token: Dict[str, Any], all_tokens: List[Dict[str, Any]]) -> bool:
        """Проверить, является ли токен действием-существительным с сущностями-участниками"""
        text = token.get('text', '').lower()
        lemma = token.get('lemma', '').lower()
        pos = token.get('pos', '')
        
        # Проверяем, что это существительное
        if pos != 'NOUN':
            return False
        
        # Проверяем, является ли токен потенциальным действием
        is_potential_action = False
        
        # Проверяем по словарю
        if lemma in self.action_dictionary:
            is_potential_action = True
        
        # Проверяем по суффиксам
        if not is_potential_action:
            for suffix in self.action_suffixes:
                if lemma.endswith(suffix):
                    is_potential_action = True
                    break
        
        # Если это не потенциальное действие, возвращаем False
        if not is_potential_action:
            return False
        
        # Дополнительное условие: у действия должны быть сущности-участники
        # Ищем существительные или местоимения, которые своим head указывают на этот токен
        has_participants = self._has_action_participants(token, all_tokens)
        
        return has_participants
    
    def _has_action_participants(self, action_token: Dict[str, Any], all_tokens: List[Dict[str, Any]]) -> bool:
        """Проверить, есть ли у действия сущности-участники"""
        action_token_id = action_token.get('slovnet_id', '')
        
        # Ищем токены, которые своим head указывают на это действие
        participants = []
        for token in all_tokens:
            token_head = token.get('head', '')
            token_pos = token.get('pos', '')
            
            # Проверяем, указывает ли head токена на наше действие
            if token_head == action_token_id:
                # Ищем существительные и местоимения как участников
                if token_pos in ['NOUN', 'PROPN', 'PRON']:
                    participants.append(token)
                    # logger.debug(f"Найден участник действия '{action_token.get('text', '')}': '{token.get('text', '')}' (pos: {token_pos})")
        
        # Действие считается действием, если у него есть хотя бы один участник
        has_participants = len(participants) > 0
        
        if has_participants:
            # logger.debug(f"Действие '{action_token.get('text', '')}' имеет {len(participants)} участников")
            pass
        else:
            logger.debug(f"Действие '{action_token.get('text', '')}' не имеет участников, пропускаем")
        
        return has_participants
    
    def _load_previous_stages_from_cache(self, state: FragmentProcessingState):
        """Загрузить результаты предыдущих этапов из кэша"""
        try:
            # Загружаем лингвистический анализ из кэша
            linguistic_cache_key = f"linguistic_analysis:{state.document_id}:{state.global_fragment_number}"
            cached_linguistic = self._load_from_cache(state, linguistic_cache_key, ignore_force_restart=True)
            if cached_linguistic:
                from fragment_models.fragment_processing_stages import LinguisticAnalysisResult
                state.linguistic_analysis = LinguisticAnalysisResult(**cached_linguistic)
                logger.debug("Лингвистический анализ загружен из кэша")
            else:
                logger.warning("Лингвистический анализ не найден в кэше")
                
        except Exception as e:
            logger.warning(f"Ошибка при загрузке предыдущих этапов из кэша: {e}")

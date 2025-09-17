"""
Этап обновления текста фрагмента на основе результатов замен
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    LinguisticAnalysisResult
)
from .fragment_base import BaseFragmentStage
from .fragment_linguistic_analysis import FragmentLinguisticAnalysisStage


class FragmentTextUpdateStage(BaseFragmentStage):
    """Этап обновления текста фрагмента на основе результатов замен"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.TEXT_UPDATE)
        self.linguistic_analysis_stage = FragmentLinguisticAnalysisStage()
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Обновляет текст фрагмента на основе результатов замен"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "text_update" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        try:
            # Проверяем и устанавливаем флаг force_restart
            self._check_and_set_force_restart(state)
            
            # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
            if state.force_restart:
                self._load_previous_stages_from_cache(state)
            
            # Определяем ключ кэша
            cache_key = f"{self.stage_name.value}:{state.document_id}:{state.global_fragment_number}"
            
            # Проверяем кэш (метод _load_from_cache уже учитывает флаг force_restart)
            cached_result = self._load_from_cache(state, cache_key)
            if cached_result:
                state.updated_text = cached_result.get('updated_text', state.content)
                state.updated_linguistic_analysis = LinguisticAnalysisResult(**cached_result.get('updated_linguistic_analysis', {}))
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state
            
            # Собираем все замены из этапов эллипсисов и кореференций
            all_replacements = self._collect_all_replacements(state)
            
            if not all_replacements:
                logger.info("Нет замен для применения к тексту")
                state.updated_text = state.content
                state.updated_linguistic_analysis = state.linguistic_analysis
                state.current_stage = self.stage_name
                
                # Сохраняем результат в кэш
                self._save_to_cache(state, cache_key, {
                    'updated_text': state.updated_text,
                    'updated_linguistic_analysis': state.updated_linguistic_analysis.dict() if state.updated_linguistic_analysis else {}
                })
                
                self._log_stage_end(state)
                return state
            
            # Применяем замены к тексту
            updated_text = self._apply_replacements_to_text(state.content, all_replacements, state.linguistic_analysis.tokens if state.linguistic_analysis else [])
            
            # Если текст изменился, запускаем лингвистический анализ заново
            if updated_text != state.content and updated_text is not None:
                logger.info(f"Текст изменился, запускаем лингвистический анализ заново")
                # Создаем временное состояние для анализа
                temp_state = FragmentProcessingState(
                    document_id=state.document_id,
                    global_fragment_number=state.global_fragment_number,
                    fragment_number=state.fragment_number,
                    topic=state.topic,
                    content=updated_text,
                    fragment_id=state.fragment_id,
                    current_stage=FragmentProcessingStage.LINGUISTIC_ANALYSIS
                )
                # Выполняем лингвистический анализ без сохранения в кэш
                temp_state = await self.linguistic_analysis_stage.process(temp_state, save_to_cache=False)
                updated_linguistic_analysis = temp_state.linguistic_analysis
            else:
                logger.info("Текст не изменился, используем существующий лингвистический анализ")
                updated_linguistic_analysis = state.linguistic_analysis
            
            # Обновляем состояние
            state.updated_text = updated_text
            state.updated_linguistic_analysis = updated_linguistic_analysis
            state.current_stage = self.stage_name
            
            # Сохраняем результат в кэш
            self._save_to_cache(state, cache_key, {
                'updated_text': state.updated_text,
                'updated_linguistic_analysis': state.updated_linguistic_analysis.dict() if state.updated_linguistic_analysis else {}
            })
            
            logger.info(f"Текст обновлен. Применено замен: {len(all_replacements)}")
            
        except Exception as e:
            logger.error(f"Ошибка обновления текста фрагмента: {e}")
            # В случае ошибки оставляем исходный текст и добавляем ошибку в состояние
            if not hasattr(state, 'errors'):
                state.errors = []
            state.errors.append(f"Обновление текста фрагмента: {e}")
            state.updated_text = state.content
            state.updated_linguistic_analysis = state.linguistic_analysis
            state.current_stage = self.stage_name
        
        self._log_stage_end(state)
        return state
    
    def _collect_all_replacements(self, state: FragmentProcessingState) -> List[Dict]:
        """Собирает все замены из этапов эллипсисов и кореференций"""
        replacements = []
        
        # Собираем замены из simple_ellipsis
        if state.simple_ellipsis and state.simple_ellipsis.ellipsis_markers:
            for marker in state.simple_ellipsis.ellipsis_markers:
                if marker.get('replacement') and not marker.get('needs_llm_resolution', True):
                    replacements.append({
                        'type': 'ellipsis',
                        'text': marker.get('text', ''),
                        'replacement': marker.get('replacement', ''),
                        'dash_position': marker.get('dash_position', 0),
                        'token_indices': marker.get('token_indices', [])
                    })
        
        # Собираем замены из llm_ellipsis (если есть)
        if state.llm_ellipsis and state.llm_ellipsis.ellipsis_markers:
            for marker in state.llm_ellipsis.ellipsis_markers:
                if marker.get('replacement'):
                    replacements.append({
                        'type': 'llm_ellipsis',
                        'text': marker.get('text', ''),
                        'replacement': marker.get('replacement', ''),
                        'dash_position': marker.get('dash_position', 0),
                        'token_indices': marker.get('token_indices', [])
                    })
        
        # Собираем замены из simple_coreference (если есть)
        if state.simple_coreference and state.simple_coreference.coreference_chains:
            for chain in state.simple_coreference.coreference_chains:
                # Кореференции не создают замены текста, они работают с цепочками
                # Пока что пропускаем их
                pass
        
        # Собираем замены из llm_coreference (если есть)
        if state.llm_coreference and state.llm_coreference.coreference_chains:
            for chain in state.llm_coreference.coreference_chains:
                # Кореференции не создают замены текста, они работают с цепочками
                # Пока что пропускаем их
                pass
        
        logger.info(f"Собрано {len(replacements)} замен для применения")
        return replacements
    
    def _apply_replacements_to_text(self, text: str, replacements: List[Dict], tokens: List[Dict]) -> str:
        """Применяет замены к тексту"""
        if not replacements:
            return text
        
        # Собираем все замены с их токенными индексами
        replacement_data = []
        
        for replacement in replacements:
            old_text = replacement.get('text', '')
            new_text = replacement.get('replacement', '')
            
            if not old_text or not new_text:
                continue
            
            if 'token_indices' in replacement:
                # Для эллипсисов используем token_indices
                token_indices = replacement.get('token_indices', [])
                if token_indices and len(tokens) > 0:
                    replacement_data.append({
                        'token_indices': token_indices,
                        'old_text': old_text,
                        'new_text': new_text,
                        'type': 'ellipsis'
                    })
            else:
                # Для кореференций используем token_index
                token_index = replacement.get('token_index', 0)
                if token_index < len(tokens):
                    replacement_data.append({
                        'token_indices': [token_index],
                        'old_text': old_text,
                        'new_text': new_text,
                        'type': 'coreference'
                    })
        
        if not replacement_data:
            return text
        
        # Сортируем замены по позиции первого токена (от начала к концу)
        replacement_data.sort(key=lambda x: min(x['token_indices']))
        
        # Собираем текст с заменами
        result_parts = []
        last_end_idx = 0
        
        for i, replacement in enumerate(replacement_data):
            token_indices = replacement['token_indices']
            new_text = replacement['new_text']
            
            # Собираем токены между последней заменой и текущей
            between_tokens = []
            for j in range(last_end_idx, min(token_indices)):
                if j < len(tokens):
                    between_tokens.append(tokens[j])
            
            # Добавляем текст между заменами
            if between_tokens:
                between_text = self._join_tokens_with_spaces(between_tokens)
                result_parts.append(between_text)
            
            # Добавляем замену
            result_parts.append(" " + new_text)
            
            # Обновляем последний обработанный индекс
            last_end_idx = max(token_indices) + 1
            
            logger.info(f"Применена замена {replacement['type']}: '{replacement['old_text']}' -> '{new_text}'")
        
        # Добавляем оставшиеся токены после последней замены
        remaining_tokens = []
        for j in range(last_end_idx, len(tokens)):
            remaining_tokens.append(tokens[j])
        
        if remaining_tokens:
            remaining_text = self._join_tokens_with_spaces(remaining_tokens)
            result_parts.append(remaining_text)
        
        return ''.join(result_parts)
    
    def _join_tokens_with_spaces(self, tokens: List[Dict]) -> str:
        """Соединяет токены с пробелами, кроме знаков препинания"""
        if not tokens:
            return ""
        
        result_parts = []
        open_bracket_marks = {'{', '[', '('}
        punctuation_marks_after = {',', '.', '!', '?', '…', ':', ';','}', ']', ')'}
        
        for i, token in enumerate(tokens):
            token_text = token.get('text', '')
            if token_text:
                result_parts.append(token_text)
                
                # Добавляем пробел, если следующий токен не является знаком препинания из списка и сам токен не является открывающей скобкой
                if i + 1 < len(tokens):
                    next_token_text = tokens[i + 1].get('text', '')
                    if next_token_text and next_token_text not in punctuation_marks_after:
                        if token_text not in open_bracket_marks:
                            result_parts.append(' ')
        
        return ''.join(result_parts)
    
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
            
            # Загружаем результаты rule_based_actions из кэша
            actions_cache_key = f"rule_based_actions:{state.document_id}:{state.global_fragment_number}"
            cached_actions = self._load_from_cache(state, actions_cache_key, ignore_force_restart=True)
            if cached_actions:
                from fragment_models.fragment_processing_stages import ActionExtractionResult
                state.rule_based_actions = ActionExtractionResult(**cached_actions)
                logger.debug("Результаты rule_based_actions загружены из кэша")
            
            # Загружаем результаты entity_builder из кэша
            entity_cache_key = f"entity_builder:{state.document_id}:{state.global_fragment_number}"
            cached_entity = self._load_from_cache(state, entity_cache_key, ignore_force_restart=True)
            if cached_entity:
                from fragment_models.fragment_processing_stages import EntityBuilderResult
                state.entity_builder = EntityBuilderResult(**cached_entity)
                logger.debug("Результаты entity_builder загружены из кэша")
            
            # Загружаем результаты simple_coreference из кэша
            coreference_cache_key = f"simple_coreference:{state.document_id}:{state.global_fragment_number}"
            cached_coreference = self._load_from_cache(state, coreference_cache_key, ignore_force_restart=True)
            if cached_coreference:
                from fragment_models.fragment_processing_stages import CoreferenceResult
                state.simple_coreference = CoreferenceResult(**cached_coreference)
                logger.debug("Результаты simple_coreference загружены из кэша")
            
            # Загружаем результаты simple_ellipsis из кэша
            ellipsis_cache_key = f"simple_ellipsis:{state.document_id}:{state.global_fragment_number}"
            cached_ellipsis = self._load_from_cache(state, ellipsis_cache_key, ignore_force_restart=True)
            if cached_ellipsis:
                from fragment_models.fragment_processing_stages import EllipsisResult
                state.simple_ellipsis = EllipsisResult(**cached_ellipsis)
                logger.debug("Результаты simple_ellipsis загружены из кэша")
                
        except Exception as e:
            logger.warning(f"Ошибка загрузки предыдущих этапов из кэша: {e}")

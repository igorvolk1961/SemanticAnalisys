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
        
        try:
            # Проверяем кэш
            cache_key = f"{self.stage_name.value}:{state.document_id}:{state.global_fragment_number}"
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
            if updated_text != state.content:
                logger.info(f"Текст изменился, запускаем лингвистический анализ заново")
                # Создаем временное состояние для анализа
                temp_state = FragmentProcessingState(
                    document_id=state.document_id,
                    global_fragment_number=state.global_fragment_number,
                    content=updated_text,
                    fragment_id=state.fragment_id,
                    current_stage=FragmentProcessingStage.LINGUISTIC_ANALYSIS
                )
                # Выполняем лингвистический анализ
                temp_state = await self.linguistic_analysis_stage.process(temp_state)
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
        if state.simple_coreference and state.simple_coreference.coreference_markers:
            for marker in state.simple_coreference.coreference_markers:
                if marker.get('replacement'):
                    replacements.append({
                        'type': 'coreference',
                        'text': marker.get('text', ''),
                        'replacement': marker.get('replacement', ''),
                        'token_index': marker.get('token_index', 0)
                    })
        
        # Собираем замены из llm_coreference (если есть)
        if state.llm_coreference and state.llm_coreference.coreference_markers:
            for marker in state.llm_coreference.coreference_markers:
                if marker.get('replacement'):
                    replacements.append({
                        'type': 'llm_coreference',
                        'text': marker.get('text', ''),
                        'replacement': marker.get('replacement', ''),
                        'token_index': marker.get('token_index', 0)
                    })
        
        logger.info(f"Собрано {len(replacements)} замен для применения")
        return replacements
    
    def _apply_replacements_to_text(self, text: str, replacements: List[Dict], tokens: List[Dict]) -> str:
        """Применяет замены к тексту"""
        if not replacements:
            return text
        
        # Сортируем замены по позиции (от конца к началу, чтобы не сбить индексы)
        def get_replacement_position(replacement):
            if 'dash_position' in replacement:
                return replacement.get('dash_position', 0)
            else:
                # Для кореференций используем позицию токена
                token_index = replacement.get('token_index', 0)
                if token_index < len(tokens):
                    return tokens[token_index].get('start', 0)
                return 0
        
        sorted_replacements = sorted(replacements, key=get_replacement_position, reverse=True)
        
        updated_text = text
        
        for replacement in sorted_replacements:
            old_text = replacement.get('text', '')
            new_text = replacement.get('replacement', '')
            
            if not old_text or not new_text:
                continue
            
            # Для эллипсисов используем dash_position
            if 'dash_position' in replacement:
                dash_pos = replacement.get('dash_position', 0)
                # Находим позицию тире в тексте
                if dash_pos < len(updated_text) and updated_text[dash_pos] in ['—', '-']:
                    # Заменяем от позиции тире
                    before = updated_text[:dash_pos]
                    after = updated_text[dash_pos + len(old_text):]
                    updated_text = before + new_text + after
                    logger.info(f"Применена замена эллипсиса: '{old_text}' -> '{new_text}'")
            else:
                # Для кореференций используем позицию токена
                token_index = replacement.get('token_index', 0)
                if token_index < len(tokens):
                    token = tokens[token_index]
                    start_pos = token.get('start', 0)
                    end_pos = token.get('end', 0)
                    
                    if start_pos < end_pos <= len(updated_text):
                        before = updated_text[:start_pos]
                        after = updated_text[end_pos:]
                        updated_text = before + new_text + after
                        logger.info(f"Применена замена кореференции: '{old_text}' -> '{new_text}'")
                    else:
                        logger.warning(f"Некорректные позиции токена для кореференции: {start_pos}-{end_pos}")
                else:
                    logger.warning(f"Некорректный индекс токена для кореференции: {token_index}")
        
        return updated_text

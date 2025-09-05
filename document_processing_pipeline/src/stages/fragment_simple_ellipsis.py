"""
Этап 4: Простое разрешение эллипсисов (тире) по правилам
"""

import sys
from pathlib import Path
from loguru import logger
from typing import List, Dict, Optional, Tuple, Any

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    EllipsisResult
)
from .fragment_base import BaseFragmentStage


class FragmentSimpleEllipsisStage(BaseFragmentStage):
    """Этап простого разрешения эллипсисов (тире) по правилам"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.SIMPLE_ELLIPSIS)
        
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Обработка фрагмента для выявления эллипсисов"""
        self._log_stage_start(state)
        
        try:
            # Проверяем конфигурацию отладки
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            
            # Определяем ключ кэша
            cache_key = f"simple_ellipsis:{state.document_id}:{state.global_fragment_number}"
            
            # Если указан принудительный перезапуск с этого этапа, не используем кэш
            if force_restart_from_stage == "simple_ellipsis":
                logger.info("Принудительный перезапуск с этапа simple_ellipsis - игнорируем кэш")
                # Но загружаем результаты предыдущих этапов из кэша
                self._load_previous_stages_from_cache(state)
            else:
                # Проверяем кэш только если нет принудительного перезапуска
                cached_result = self._load_from_cache(state, cache_key)
                if cached_result:
                    state.simple_ellipsis = EllipsisResult(**cached_result)
                    state.current_stage = self.stage_name
                    self._log_stage_end(state)
                    return state
            
            # Выявляем эллипсисы в тексте
            ellipsis_markers = self._detect_ellipsis_markers(state.linguistic_analysis)
            
            # Проверяем, есть ли неразрешенные тире, требующие LLM обработки
            unresolved_dashes = [marker for marker in ellipsis_markers if marker.get("needs_llm_resolution", False)]
            needs_llm_resolution = len(unresolved_dashes) > 0
            
            # Создаем результат
            result = EllipsisResult(
                resolved_text=state.content,  # Текст остается исходным
                ellipsis_markers=ellipsis_markers,
                method="simple_rules",
                needs_llm_resolution=needs_llm_resolution
            )
            
            # Сохраняем результат
            state.simple_ellipsis = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result)
            
            self._log_stage_end(state)
            return state
            
        except Exception as e:
            self._handle_error(state, e)
            return state
    
    def _detect_ellipsis_markers(self, linguistic_analysis) -> List[Dict[str, Any]]:
        """Выявление маркеров эллипсисов с использованием токенов"""
        ellipsis_markers = []
        
        if not linguistic_analysis:
            logger.warning("Лингвистический анализ недоступен, пропускаем анализ эллипсисов")
            return ellipsis_markers
        
        # Получаем токены и предложения из лингвистического анализа
        slovnet_tokens = linguistic_analysis.slovnet_analysis.get('tokens', []) if hasattr(linguistic_analysis, 'slovnet_analysis') else []
        spacy_tokens = linguistic_analysis.spacy_analysis.get('tokens', []) if hasattr(linguistic_analysis, 'spacy_analysis') else []
        sentences = linguistic_analysis.sentences if hasattr(linguistic_analysis, 'sentences') else []
        
        if not slovnet_tokens or not spacy_tokens:
            logger.warning("Недостаточно данных лингвистического анализа")
            return ellipsis_markers
        
        # Находим все тире в токенах
        dash_tokens = self._find_dash_tokens(spacy_tokens)
        
        for dash_token_idx in dash_tokens:
            # Анализируем каждое тире
            analysis_result = self._analyze_dash_token(dash_token_idx, spacy_tokens, slovnet_tokens, sentences)
            
            if analysis_result:
                ellipsis_markers.append(analysis_result)
        
        logger.info(f"Найдено {len(ellipsis_markers)} маркеров эллипсисов")
        return ellipsis_markers
    
    
    def _find_token_at_position(self, tokens: List[Dict], position: int) -> Optional[int]:
        """Найти индекс токена, содержащего указанную позицию"""
        for i, token in enumerate(tokens):
            if token.get('start', 0) <= position <= token.get('end', 0):
                return i
        return None
    
    def _is_adjective_singular(self, spacy_token: Dict, slovnet_token: Optional[Dict]) -> bool:
        """Проверить, является ли токен прилагательным в единственном числе"""
        # Проверяем часть речи
        if spacy_token.get('pos') != 'ADJ':
            return False
        
        # Проверяем число
        if slovnet_token:
            number = slovnet_token.get('feats', {}).get('Number')
            return number == 'Sing'
        
        return False
    
    def _find_colon_before_position(self, text: str, position: int) -> Optional[int]:
        """Найти позицию двоеточия перед указанной позицией"""
        text_before = text[:position]
        colon_pos = text_before.rfind(':')
        return colon_pos if colon_pos != -1 else None
    
    def _find_colon_token_before_dash(self, spacy_tokens: List[Dict], dash_token_idx: int) -> Optional[int]:
        """Найти индекс токена двоеточия перед тире"""
        # Ищем от тире к началу
        for i in range(dash_token_idx - 1, -1, -1):
            if i >= len(spacy_tokens):
                continue
                
            spacy_token = spacy_tokens[i]
            
            # Проверяем, что это двоеточие
            if spacy_token.get('text') == ':':
                return i
        
        return None
    
    def _has_plural_noun_before_position(self, spacy_tokens: List[Dict], slovnet_tokens: List[Dict], start_idx: int) -> bool:
        """Проверить, есть ли существительное во множественном числе от позиции к началу"""
        for i in range(start_idx - 1, -1, -1):
            if i >= len(spacy_tokens) or i >= len(slovnet_tokens):
                continue
                
            spacy_token = spacy_tokens[i]
            slovnet_token = slovnet_tokens[i]
            
            # Проверяем, что это существительное
            if spacy_token.get('pos') != 'NOUN':
                continue
            
            # Проверяем число
            number = slovnet_token.get('feats', {}).get('Number')
            if number == 'Plur':
                return True
        
        return False
    
    def _find_noun_before_dash(self, spacy_tokens: List[Dict], slovnet_tokens: List[Dict], dash_token_idx: int) -> Optional[Dict]:
        """Найти существительное непосредственно перед тире"""
        # Ищем от тире к началу
        for i in range(dash_token_idx - 1, -1, -1):
            if i >= len(spacy_tokens) or i >= len(slovnet_tokens):
                continue
                
            spacy_token = spacy_tokens[i]
            slovnet_token = slovnet_tokens[i]
            
            # Пропускаем знаки препинания и пробелы
            if spacy_token.get('pos') in ['PUNCT', 'SPACE']:
                continue
            
            # Проверяем, что это существительное
            if spacy_token.get('pos') == 'NOUN':
                return slovnet_token
        
        return None
    
    def _load_previous_stages_from_cache(self, state: FragmentProcessingState):
        """Загрузить результаты предыдущих этапов из кэша"""
        try:
            # Загружаем лингвистический анализ из кэша
            linguistic_cache_key = f"linguistic_analysis:{state.document_id}:{state.global_fragment_number}"
            cached_linguistic = self._load_from_cache(state, linguistic_cache_key)
            if cached_linguistic:
                from fragment_models.fragment_processing_stages import LinguisticAnalysisResult
                state.linguistic_analysis = LinguisticAnalysisResult(**cached_linguistic)
                logger.info("Лингвистический анализ загружен из кэша")
            else:
                logger.warning("Лингвистический анализ не найден в кэше")
                
        except Exception as e:
            logger.warning(f"Ошибка при загрузке предыдущих этапов из кэша: {e}")
    
    def _find_dash_tokens(self, spacy_tokens: List[Dict]) -> List[int]:
        """Найти все токены тире в списке токенов"""
        dash_tokens = []
        for i, token in enumerate(spacy_tokens):
            token_text = token.get('text', '')
            if token_text in ['—', '–', '-']:
                dash_tokens.append(i)
        return dash_tokens
    
    def _analyze_dash_token(self, dash_token_idx: int, spacy_tokens: List[Dict], slovnet_tokens: List[Dict], sentences: List[Dict]) -> Optional[Dict[str, Any]]:
        """Анализ конкретного токена тире"""
        
        # Получаем токены вокруг тире
        if dash_token_idx + 1 >= len(spacy_tokens):
            return None
        
        token_after_dash = spacy_tokens[dash_token_idx + 1]
        slovnet_token_after = slovnet_tokens[dash_token_idx + 1] if dash_token_idx + 1 < len(slovnet_tokens) else None
        
        # Проверяем, что после тире идет прилагательное в единственном числе
        if not self._is_adjective_singular(token_after_dash, slovnet_token_after):
            return self._create_unresolved_dash_marker(dash_token_idx, spacy_tokens)
        
        # Ищем двоеточие перед тире
        colon_token_idx = self._find_colon_token_before_dash(spacy_tokens, dash_token_idx)
        if colon_token_idx is None:
            return self._create_unresolved_dash_marker(dash_token_idx, spacy_tokens)
        
        # Ищем существительное во множественном числе от двоеточия к началу для проверки контекста
        has_plural_noun = self._has_plural_noun_before_position(spacy_tokens, slovnet_tokens, colon_token_idx)
        if not has_plural_noun:
            return self._create_unresolved_dash_marker(dash_token_idx, spacy_tokens)
        
        # Находим существительное непосредственно перед тире
        noun_before_dash = self._find_noun_before_dash(spacy_tokens, slovnet_tokens, dash_token_idx)
        
        if noun_before_dash:
            # Получаем текст существительного
            noun_text = noun_before_dash.get('text', '')
            
            return {
                "type": "enumeration_attribute",
                "start_pos": spacy_tokens[dash_token_idx].get('start', 0),
                "end_pos": spacy_tokens[dash_token_idx].get('end', 0),
                "text": spacy_tokens[dash_token_idx].get('text', ''),
                "replacement": f"вид {noun_text} имеет значение",
                "confidence": 0.9,
                "needs_llm_resolution": False,
                "description": "Перечисление с атрибутом"
            }
        
        return self._create_unresolved_dash_marker(dash_token_idx, spacy_tokens)
    
    def _create_unresolved_dash_marker(self, dash_token_idx: int, spacy_tokens: List[Dict]) -> Dict[str, Any]:
        """Создать маркер неразрешенного тире"""
        dash_token = spacy_tokens[dash_token_idx]
        return {
            "type": "unresolved_dash",
            "start_pos": dash_token.get('start', 0),
            "end_pos": dash_token.get('end', 0),
            "text": dash_token.get('text', ''),
            "description": f"Неразрешенное тире: {dash_token.get('text', '')}",
            "confidence": 0.5,
            "needs_llm_resolution": True
        }

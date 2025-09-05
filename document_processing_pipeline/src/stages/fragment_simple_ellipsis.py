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
        # Используем объединенные токены вместо исходных slovnet_tokens
        tokens = linguistic_analysis.tokens if hasattr(linguistic_analysis, 'tokens') else []
        sentences = linguistic_analysis.sentences if hasattr(linguistic_analysis, 'sentences') else []
        
        if not tokens:
            logger.warning("Недостаточно данных лингвистического анализа")
            return ellipsis_markers
        
        # Находим все тире в токенах (используем объединенные токены)
        dash_tokens = self._find_dash_tokens(tokens)
        
        for dash_token_idx in dash_tokens:
            # Анализируем каждое тире
            analysis_result = self._analyze_dash_token(dash_token_idx, tokens, sentences)
            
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
    
    def _is_adjective_singular(self, token: Dict, token_data: Optional[Dict]) -> bool:
        """Проверить, является ли токен прилагательным в единственном числе"""
        # Проверяем часть речи (используем spacy_pos из объединенного токена)
        if token.get('spacy_pos') != 'ADJ':
            return False
        
        # Проверяем число
        if token_data:
            number = token_data.get('feats', {}).get('Number')
            return number == 'Sing'
        
        return False
    
    def _find_colon_before_position(self, text: str, position: int) -> Optional[int]:
        """Найти позицию двоеточия перед указанной позицией"""
        text_before = text[:position]
        colon_pos = text_before.rfind(':')
        return colon_pos if colon_pos != -1 else None
    
    def _find_colon_token_before_dash(self, tokens: List[Dict], dash_token_idx: int) -> Optional[int]:
        """Найти индекс токена двоеточия перед тире"""
        # Ищем от тире к началу
        for i in range(dash_token_idx - 1, -1, -1):
            if i >= len(tokens):
                continue
                
            token = tokens[i]
            
            # Проверяем, что это двоеточие
            if token.get('text') == ':':
                return i
        
        return None
    
    def _has_plural_noun_before_position(self, tokens: List[Dict], start_idx: int) -> bool:
        """Проверить, есть ли существительное во множественном числе от позиции к началу"""
        for i in range(start_idx - 1, -1, -1):
            if i >= len(tokens):
                continue
                
            token = tokens[i]
            
            # Проверяем, что это существительное
            if token.get('spacy_pos') != 'NOUN':
                continue
            
            # Проверяем число
            number = token.get('feats', {}).get('Number')
            if number == 'Plur':
                return True
        
        return False
    
    def _find_noun_before_dash(self, tokens: List[Dict], dash_token_idx: int) -> Optional[Dict]:
        """Найти существительное непосредственно перед тире"""
        # Ищем от тире к началу
        for i in range(dash_token_idx - 1, -1, -1):
            if i >= len(tokens):
                continue
                
            token = tokens[i]
            
            # Пропускаем знаки препинания и пробелы
            if token.get('spacy_pos') in ['PUNCT', 'SPACE']:
                continue
            
            # Проверяем, что это существительное
            if token.get('spacy_pos') == 'NOUN':
                return token
        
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
    
    def _analyze_dash_token(self, dash_token_idx: int, tokens: List[Dict], sentences: List[Dict]) -> Optional[Dict[str, Any]]:
        """Анализ конкретного токена тире"""
        
        # Получаем токены вокруг тире
        if dash_token_idx + 1 >= len(tokens):
            return None
        
        token_after_dash = tokens[dash_token_idx + 1]
        
        # Проверяем случай замены тире глаголом "является"/"являются"
        verb_replacement = self._check_verb_replacement_case(tokens, dash_token_idx)
        if verb_replacement:
            return verb_replacement
        
        # Проверяем случай замены тире глаголом "равняется" для чисел/числительных
        equals_replacement = self._check_equals_replacement_case(tokens, dash_token_idx)
        if equals_replacement:
            return equals_replacement
        
        
        return self._create_unresolved_dash_marker(dash_token_idx, tokens)
    
    def _check_verb_replacement_case(self, tokens: List[Dict], dash_token_idx: int) -> Optional[Dict[str, Any]]:
        """Проверить случай замены тире глаголом 'является'/'являются'"""
        
        # Получаем тексты слева и справа от тире до ближайших знаков препинания
        left_text, left_nouns = self._get_text_and_nouns_before_punctuation(tokens, dash_token_idx)
        right_text, right_nouns = self._get_text_and_nouns_after_punctuation(tokens, dash_token_idx)
        
        # Проверяем условия:
        # 1. В обеих частях нет глаголов
        if self._has_verbs_in_text(left_text, tokens, dash_token_idx, 'left') or \
           self._has_verbs_in_text(right_text, tokens, dash_token_idx, 'right'):
            return None
        
        # 2. В обеих частях есть существительные в именительном падеже
        if not left_nouns or not right_nouns:
            return None
        
        # 3. После тире только одно существительное
        if len(right_nouns) != 1:
            return None
        
        # 4. Все существительные в именительном падеже
        if not self._all_nouns_in_nominative(left_nouns) or \
           not self._all_nouns_in_nominative(right_nouns):
            return None
        
        # Определяем число существительного после тире для выбора глагола
        right_noun = right_nouns[0]
        number = right_noun.get('feats', {}).get('Number', 'Sing')
        verb = "являются" if number == 'Plur' else "является"
        
        return {
            "type": "verb_replacement",
            "start_pos": tokens[dash_token_idx].get('start', 0),
            "end_pos": tokens[dash_token_idx].get('end', 0),
            "text": tokens[dash_token_idx].get('text', ''),
            "replacement": verb,
            "confidence": 0.8,
            "needs_llm_resolution": False,
            "description": f"Замена тире глаголом '{verb}'"
        }
    
    def _get_text_and_nouns_before_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> Tuple[str, List[Dict]]:
        """Получить текст и существительные слева от тире до знака препинания"""
        text_parts = []
        nouns = []
        
        # Идем от тире к началу до знака препинания
        for i in range(dash_token_idx - 1, -1, -1):
            token = tokens[i]
            token_text = token.get('text', '')
            pos = token.get('spacy_pos', '')
            
            # Останавливаемся на знаке препинания (кроме запятой)
            if pos == 'PUNCT' and token_text not in [',', ';']:
                break
            
            # Пропускаем пробелы
            if pos == 'SPACE':
                continue
                
            text_parts.insert(0, token_text)
            
            # Собираем существительные
            if pos == 'NOUN':
                nouns.insert(0, token)
        
        return ' '.join(text_parts), nouns
    
    def _get_text_and_nouns_after_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> Tuple[str, List[Dict]]:
        """Получить текст и существительные справа от тире до знака препинания"""
        text_parts = []
        nouns = []
        
        # Идем от тире к концу до знака препинания
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            token_text = token.get('text', '')
            pos = token.get('spacy_pos', '')
            
            # Останавливаемся на знаке препинания (кроме запятой)
            if pos == 'PUNCT' and token_text not in [',', ';']:
                break
            
            # Пропускаем пробелы
            if pos == 'SPACE':
                continue
                
            text_parts.append(token_text)
            
            # Собираем существительные
            if pos == 'NOUN':
                nouns.append(token)
        
        return ' '.join(text_parts), nouns
    
    def _check_equals_replacement_case(self, tokens: List[Dict], dash_token_idx: int) -> Optional[Dict[str, Any]]:
        """Проверить случай замены тире глаголом 'равняется' для чисел/числительных"""
        
        # Получаем тексты слева и справа от тире до ближайших знаков препинания
        left_text, left_nouns = self._get_text_and_nouns_before_punctuation(tokens, dash_token_idx)
        right_text, right_numerals = self._get_text_and_numerals_after_punctuation(tokens, dash_token_idx)
        
        # Проверяем условия:
        # 1. В обеих частях нет глаголов
        if self._has_verbs_in_text(left_text, tokens, dash_token_idx, 'left') or \
           self._has_verbs_in_text(right_text, tokens, dash_token_idx, 'right'):
            return None
        
        # 2. Слева есть существительные в именительном падеже
        if not left_nouns:
            return None
        
        # 3. Справа есть число или числительное в именительном падеже
        if not right_numerals:
            return None
        
        # 4. Все существительные слева в именительном падеже
        if not self._all_nouns_in_nominative(left_nouns):
            return None
        
        # 5. Все числительные справа в именительном падеже
        if not self._all_numerals_in_nominative(right_numerals):
            return None
        
        return {
            "type": "equals_replacement",
            "start_pos": tokens[dash_token_idx].get('start', 0),
            "end_pos": tokens[dash_token_idx].get('end', 0),
            "text": tokens[dash_token_idx].get('text', ''),
            "replacement": "равняется",
            "confidence": 0.8,
            "needs_llm_resolution": False,
            "description": "Замена тире глаголом 'равняется'"
        }
    
    def _get_text_and_numerals_after_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> Tuple[str, List[Dict]]:
        """Получить текст и числительные справа от тире до знака препинания"""
        text_parts = []
        numerals = []
        
        # Идем от тире к концу до знака препинания
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            token_text = token.get('text', '')
            pos = token.get('spacy_pos', '')
            
            # Останавливаемся на знаке препинания (кроме запятой)
            if pos == 'PUNCT' and token_text not in [',', ';']:
                break
            
            # Пропускаем пробелы
            if pos == 'SPACE':
                continue
                
            text_parts.append(token_text)
            
            # Собираем числительные и числа
            if pos in ['NUM', 'NOUN'] and self._is_numeral_or_number(token):
                numerals.append(token)
        
        return ' '.join(text_parts), numerals
    
    def _is_numeral_or_number(self, token: Dict) -> bool:
        """Проверить, является ли токен числом или числительным"""
        pos = token.get('spacy_pos', '')
        text = token.get('text', '')
        
        # Проверяем по части речи
        if pos == 'NUM':
            return True
        
        # Проверяем, если это существительное, то может быть числительным
        if pos == 'NOUN':
            # Проверяем морфологические признаки
            feats = token.get('feats', {})
            # Числительные часто имеют признаки NumType
            if 'NumType' in feats:
                return True
            # Или это может быть числовое существительное (например, "два", "три")
            if text.isdigit() or any(char.isdigit() for char in text):
                return True
        
        return False
    
    def _all_numerals_in_nominative(self, numerals: List[Dict]) -> bool:
        """Проверить, что все числительные в именительном падеже"""
        for numeral in numerals:
            case = numeral.get('feats', {}).get('Case', '')
            if case != 'Nom':
                return False
        return True
    
    
    
    
    
    def _has_verbs_in_text(self, text: str, tokens: List[Dict], dash_token_idx: int, direction: str) -> bool:
        """Проверить, есть ли глаголы в указанном тексте"""
        if direction == 'left':
            start_idx = 0
            end_idx = dash_token_idx
        else:  # right
            start_idx = dash_token_idx + 1
            end_idx = len(tokens)
        
        for i in range(start_idx, end_idx):
            if i >= len(tokens):
                continue
            token = tokens[i]
            pos = token.get('spacy_pos', '')
            
            # Проверяем, что это глагол
            if pos == 'VERB':
                return True
        
        return False
    
    def _all_nouns_in_nominative(self, nouns: List[Dict]) -> bool:
        """Проверить, что все существительные в именительном падеже"""
        for noun in nouns:
            case = noun.get('feats', {}).get('Case', '')
            if case != 'Nom':
                return False
        return True
    
    def _create_unresolved_dash_marker(self, dash_token_idx: int, tokens: List[Dict]) -> Dict[str, Any]:
        """Создать маркер неразрешенного тире"""
        dash_token = tokens[dash_token_idx]
        return {
            "type": "unresolved_dash",
            "start_pos": dash_token.get('start', 0),
            "end_pos": dash_token.get('end', 0),
            "text": dash_token.get('text', ''),
            "description": f"Неразрешенное тире: {dash_token.get('text', '')}",
            "confidence": 0.5,
            "needs_llm_resolution": True
        }

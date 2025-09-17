"""
Этап 4: Простое разрешение эллипсисов (тире) по правилам
"""

import sys
from pathlib import Path
from loguru import logger
from typing import List, Dict, Optional, Tuple, Any

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

# Импортируем утилиты морфологии
from utils.morphology_utils import morphology_helper

# Импортируем фабрику обработчиков замен
from .simple_ellipsis.replacement_handler_factory import ReplacementHandlerFactory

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
        self.replacement_handler_factory = ReplacementHandlerFactory()
        
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Обработка фрагмента для выявления эллипсисов"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "simple_ellipsis" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        try:
            # Проверяем и устанавливаем флаг force_restart
            self._check_and_set_force_restart(state)
            
            # Определяем ключ кэша
            cache_key = f"simple_ellipsis:{state.document_id}:{state.global_fragment_number}"
            
            # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
            if state.force_restart:
                self._load_previous_stages_from_cache(state)
                # При force_restart всегда пересоздаем маркеры эллипсисов
                ellipsis_markers = self._detect_ellipsis_markers(state.linguistic_analysis)
            else:
                # Проверяем кэш только если force_restart=False
                cached_result = self._load_from_cache(state, cache_key)
                if cached_result:
                    state.simple_ellipsis = EllipsisResult(**cached_result)
                    state.current_stage = self.stage_name
                    self._log_stage_end(state)
                    return state
                
                # Выявляем эллипсисы в тексте
                ellipsis_markers = self._detect_ellipsis_markers(state.linguistic_analysis)
            
            # LLM валидация теперь выполняется в отдельном этапе FragmentLLMEllipsisValidationStage
            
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
        
        # logger.info(f"Найдено {len(ellipsis_markers)} маркеров эллипсисов")
        return ellipsis_markers
    
    
    def _find_token_at_position(self, tokens: List[Dict], position: int) -> Optional[int]:
        """Найти индекс токена, содержащего указанную позицию"""
        for i, token in enumerate(tokens):
            if token.get('start', 0) <= position <= token.get('end', 0):
                return i
        return None
    
    def _is_adjective_singular(self, token: Dict, token_data: Optional[Dict]) -> bool:
        """Проверить, является ли токен прилагательным в единственном числе"""
        # Проверяем часть речи (используем pos из объединенного токена)
        if token.get('pos') != 'ADJ':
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
            if token.get('pos') != 'NOUN':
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
            if token.get('pos') in ['PUNCT', 'SPACE']:
                continue
            
            # Проверяем, что это существительное
            if token.get('pos') == 'NOUN':
                return token
        
        return None
    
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
    
    def _find_dash_tokens(self, spacy_tokens: List[Dict]) -> List[int]:
        """Найти все токены тире в списке токенов"""
        dash_tokens = []
        for i, token in enumerate(spacy_tokens):
            token_text = token.get('text', '')
            if token_text in ['—', '–', '-']:
                dash_tokens.append(i)
        return dash_tokens
    
    def _analyze_dash_token(self, dash_token_idx: int, tokens: List[Dict], sentences: List[Dict]) -> Optional[Dict[str, Any]]:
        """Анализ конкретного токена тире с помощью модульных обработчиков"""
        
        # Получаем токены вокруг тире
        if dash_token_idx + 1 >= len(tokens):
            return None
        
        # Используем фабрику обработчиков для поиска подходящего обработчика
        result = self.replacement_handler_factory.process_dash(tokens, dash_token_idx, sentences)
        
        if result:
            return result
        
        # Если ни один обработчик не подошел, создаем неразрешенный маркер
        return self._create_unresolved_dash_marker(dash_token_idx, tokens)
    
    
    def _check_verb_replacement_case(self, tokens: List[Dict], dash_token_idx: int) -> Optional[Dict[str, Any]]:
        """Проверить случай замены тире глаголом 'является'/'являются'"""
        
        # Получаем тексты слева и справа от тире до ближайших знаков препинания
        left_text, left_nouns, left_tokens = self._get_text_and_nouns_before_punctuation(tokens, dash_token_idx)
        right_text, right_nouns, right_tokens = self._get_text_and_nouns_after_punctuation(tokens, dash_token_idx)
        
        # Проверяем условия:
        # 1. В обеих частях нет глаголов
        if self._has_verbs_in_tokens(left_tokens) or self._has_verbs_in_tokens(right_tokens):
            return None
        
        # 2. В обеих частях есть существительные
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
        
        # Формируем текст: тире + существительное
        dash_text = tokens[dash_token_idx].get('text', '')
        noun_text = right_noun.get('text', '')
        text_with_noun = f"{dash_text} {noun_text}"
        
        # Формируем замену: глагол + существительное в творительном падеже
        inflected_noun = morphology_helper.inflect_word(noun_text, 'Ins', number)
        if inflected_noun:
            noun_text = inflected_noun
        replacement_with_noun = f"{verb} {noun_text}"
        
        return {
            "type": "verb_replacement",
            "text": text_with_noun,
            "replacement": replacement_with_noun,
            "confidence": 0.8,
            "needs_llm_resolution": False,
            "description": f"Замена тире глаголом '{verb}'"
        }
    
    def _get_text_and_nouns_before_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> Tuple[str, List[Dict], List[Dict]]:
        """Получить текст, существительные и все токены слева от тире до знака препинания"""
        text_parts = []
        nouns = []
        left_tokens = []
        
        # Идем от тире к началу до знака препинания
        for i in range(dash_token_idx - 1, -1, -1):
            token = tokens[i]
            token_text = token.get('text', '')
            pos = token.get('pos', '')
            
            # Останавливаемся на знаке препинания (кроме запятой)
            if pos == 'PUNCT' and token_text not in [',', ';']:
                break
            
            # Пропускаем пробелы
            if pos == 'SPACE':
                continue
                
            text_parts.insert(0, token_text)
            left_tokens.insert(0, token)  # Добавляем в начало, чтобы сохранить порядок
            
            # Собираем существительные
            if pos == 'NOUN':
                nouns.insert(0, token)
        
        return ' '.join(text_parts), nouns, left_tokens
    
    def _get_text_and_nouns_after_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> Tuple[str, List[Dict], List[Dict]]:
        """Получить текст, существительные и все токены справа от тире до знака препинания"""
        text_parts = []
        nouns = []
        right_tokens = []
        
        # Идем от тире к концу до знака препинания
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            token_text = token.get('text', '')
            pos = token.get('pos', '')
            
            # Останавливаемся на знаке препинания (кроме запятой)
            if pos == 'PUNCT' and token_text not in [',', ';']:
                break
            
            # Пропускаем пробелы
            if pos == 'SPACE':
                continue
                
            text_parts.append(token_text)
            right_tokens.append(token)
            
            # Собираем существительные
            if pos == 'NOUN':
                nouns.append(token)
        
        return ' '.join(text_parts), nouns, right_tokens
    
    def _check_equals_replacement_case(self, tokens: List[Dict], dash_token_idx: int) -> Optional[Dict[str, Any]]:
        """Проверить случай замены тире глаголом 'равняется' для чисел/числительных"""
        
        # Получаем тексты слева и справа от тире до ближайших знаков препинания
        left_text, left_nouns, left_tokens = self._get_text_and_nouns_before_punctuation(tokens, dash_token_idx)
        right_text, right_numerals, right_tokens = self._get_text_and_numerals_after_punctuation(tokens, dash_token_idx)
        
        # Проверяем условия:
        # 1. В обеих частях нет глаголов
        if self._has_verbs_in_tokens(left_tokens) or self._has_verbs_in_tokens(right_tokens):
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
            "text": tokens[dash_token_idx].get('text', ''),
            "replacement": "равняется",
            "confidence": 0.8,
            "needs_llm_resolution": False,
            "description": "Замена тире глаголом 'равняется'"
        }
    
    def _get_text_and_numerals_after_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> Tuple[str, List[Dict], List[Dict]]:
        """Получить текст, числительные и все токены справа от тире до знака препинания"""
        text_parts = []
        numerals = []
        right_tokens = []
        
        # Идем от тире к концу до знака препинания
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            token_text = token.get('text', '')
            pos = token.get('pos', '')
            
            # Останавливаемся на знаке препинания (кроме запятой)
            if pos == 'PUNCT' and token_text not in [',', ';']:
                break
            
            # Пропускаем пробелы
            if pos == 'SPACE':
                continue
                
            text_parts.append(token_text)
            right_tokens.append(token)
            
            # Собираем числительные и числа
            if pos in ['NUM', 'NOUN'] and self._is_numeral_or_number(token):
                numerals.append(token)
        
        return ' '.join(text_parts), numerals, right_tokens
    
    def _has_verbs_in_tokens(self, tokens: List[Dict]) -> bool:
        """Проверить, есть ли глаголы в списке токенов"""
        for token in tokens:
            pos = token.get('pos', '')
            
            # Проверяем, что это глагол
            if pos == 'VERB':
                return True
                
        return False
    
    def _is_numeral_or_number(self, token: Dict) -> bool:
        """Проверить, является ли токен числом или числительным (только надежные случаи)"""
        pos = token.get('pos', '')
        text = token.get('text', '')
        
        # Принимаем только явно определенные числительные
        if pos == 'NUM':
            return True
        
        # Для существительных требуем явные морфологические признаки
        if pos == 'NOUN':
            feats = token.get('feats', {})
            # Числительные часто имеют признаки NumType
            if 'NumType' in feats:
                return True
            # Или это может быть числовое существительное (например, "два", "три")
            if text.isdigit() or any(char.isdigit() for char in text):
                return True
        
        return False
    
    def _all_numerals_in_nominative(self, numerals: List[Dict]) -> bool:
        """Проверить, что все числительные в именительном падеже (только надежные случаи)"""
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
            pos = token.get('pos', '')
            
            # Проверяем, что это глагол
            if pos == 'VERB':
                return True
        
        return False
    
    def _all_nouns_in_nominative(self, nouns: List[Dict]) -> bool:
        """Проверить, что все существительные в именительном падеже (только надежные случаи)"""
        for noun in nouns:
            case = noun.get('feats', {}).get('Case', '')
            # Принимаем только явно определенные случаи: Nom и Acc (из-за ошибок SpaCy)
            # Случаи с неопределенным падежом передаем в LLM
            if case not in ['Nom', 'Acc']:
                return False
        return True
    
    def _has_nominative_nouns(self, nouns: List[Dict]) -> bool:
        """Проверить, есть ли хотя бы одно существительное в именительном падеже (только надежные случаи)"""
        for noun in nouns:
            case = noun.get('feats', {}).get('Case', '')
            # Принимаем только явно определенные случаи: Nom и Acc (из-за ошибок SpaCy)
            # Случаи с неопределенным падежом передаем в LLM
            if case in ['Nom', 'Acc']:
                return True
        return False
    
    def _check_adjective_replacement_case(self, tokens: List[Dict], dash_token_idx: int) -> Optional[Dict[str, Any]]:
        """Проверить случай замены тире конструкцией с прилагательным"""
        
        # Получаем токены справа от тире до знака препинания
        right_text, right_adjectives, right_tokens = self._get_text_and_adjectives_after_punctuation(tokens, dash_token_idx)
        
        # Проверяем условия:
        # 1. Справа нет глаголов
        if self._has_verbs_in_tokens(right_tokens):
            return None
        
        # 2. Справа есть прилагательные
        if not right_adjectives:
            return None
        
        # 3. Только одно прилагательное (простая конструкция)
        if len(right_adjectives) != 1:
            return None
        
        # 4. Нет существительного между тире и следующим знаком препинания, к которому относится прилагательное
        if self._has_noun_for_adjective(right_tokens, right_adjectives[0]):
            return None
        
        # 5. Ищем двоеточие перед тире и анализируем контекст
        adjective = right_adjectives[0]
        adjective_features = adjective.get('feats', {})
        colon_context = self._find_colon_context(tokens, dash_token_idx, adjective)
        if not colon_context:
            return None
        
        # 6. Проверяем совпадение падежей
        if not self._check_case_match(colon_context['noun'], adjective_features):
            return None
        
        # 7. Создаем замену с согласованием
        replacement_text = self._create_adjective_replacement(
            colon_context['verb'],
            adjective,
            colon_context['noun'],
            colon_context.get('nmod_nouns', [])
        )
        
        # Создаем маркер эллипсиса
        return {
            "type": "adjective_replacement",
            "text": f"— {adjective.get('text', '')}",
            "replacement": replacement_text,
            "confidence": 0.8,
            "needs_llm_resolution": False,
            "description": f"Замена тире конструкцией '{replacement_text}'"
        }
    
    def _get_text_and_adjectives_after_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> Tuple[str, List[Dict], List[Dict]]:
        """Получить текст, прилагательные и все токены справа от тире до знака препинания"""
        text_parts = []
        adjectives = []
        right_tokens = []
        
        # Идем от тире к концу до знака препинания
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            token_text = token.get('text', '')
            pos = token.get('pos', '')
            
            # Останавливаемся на знаке препинания (кроме запятой и точки с запятой)
            if pos == 'PUNCT' and token_text not in [',', ';']:
                break
            
            # Пропускаем пробелы
            if pos == 'SPACE':
                continue
            
            text_parts.append(token_text)
            right_tokens.append(token)
            
            # Собираем прилагательные
            if pos == 'ADJ':
                adjectives.append(token)
        
        return ' '.join(text_parts), adjectives, right_tokens
    
    def _has_noun_for_adjective(self, tokens: List[Dict], adjective: Dict) -> bool:
        """Проверить, есть ли существительное, к которому относится прилагательное"""
        # Простая проверка: если есть существительные в токенах, то прилагательное может к ним относиться
        for token in tokens:
            if token.get('pos') == 'NOUN':
                return True
        return False
    
    def _find_colon_context(self, tokens: List[Dict], dash_token_idx: int, adjective: Dict) -> Optional[Dict]:
        """Найти контекст двоеточия перед тире в том же предложении"""
        # Получаем номер предложения для токена тире
        dash_token = tokens[dash_token_idx]
        dash_sentence_id = dash_token.get('sentence_id')
        
        if dash_sentence_id is None:
            return None
        
        # Получаем падеж прилагательного для сравнения
        adjective_case = adjective.get('feats', {}).get('Case', '')
        if not adjective_case:
            return None
        
        # Ищем двоеточие перед тире в том же предложении
        colon_idx = None
        for i in range(dash_token_idx - 1, -1, -1):
            token = tokens[i]
            token_sentence_id = token.get('sentence_id')
            
            # Если токен из другого предложения, прекращаем поиск
            if token_sentence_id != dash_sentence_id:
                break
            
            # Ищем двоеточие
            if token.get('pos') == 'PUNCT' and token.get('text') == ':':
                colon_idx = i
                break
        
        if colon_idx is None:
            return None
        
        # Ищем все существительные перед двоеточием в том же предложении
        # и берем ближайшее к двоеточию
        found_nouns = []
        
        for i in range(colon_idx - 1, -1, -1):
            token = tokens[i]
            pos = token.get('pos', '')
            token_sentence_id = token.get('sentence_id')
            
            # Если токен из другого предложения, прекращаем поиск
            if token_sentence_id != dash_sentence_id:
                break
            
            # Останавливаемся на знаке препинания (кроме запятой и точки с запятой)
            if pos == 'PUNCT' and token.get('text') not in [',', ';']:
                break
            
            # Пропускаем пробелы
            if pos == 'SPACE':
                continue
            
            # Ищем существительные в том же падеже, что и прилагательное
            if pos == 'NOUN':
                noun_case = token.get('feats', {}).get('Case', '')
                
                # Проверяем совпадение падежа с учетом взаимозаменяемости именительного и винительного
                case_match = False
                if adjective_case == 'Nom':
                    # Прилагательное в именительном - проверяем именительный или винительный существительного
                    case_match = noun_case in ['Nom', 'Acc']
                elif adjective_case == 'Acc':
                    # Прилагательное в винительном - проверяем именительный или винительный существительного
                    case_match = noun_case in ['Nom', 'Acc']
                else:
                    # Для других падежей проверяем точное совпадение
                    case_match = noun_case == adjective_case
                
                if case_match:
                    found_nouns.append(token)
        
        # Если нашли существительные, берем ближайшее к двоеточию (первое в списке)
        if found_nouns:
            noun = found_nouns[0]  # Ближайшее к двоеточию
            
            # Определяем глагол по head для этого существительного
            verb = self._find_verb_by_head(noun, tokens)
            if verb:
                # Ищем nmod связи для этого существительного
                nmod_nouns = self._find_nmod_nouns(noun, tokens)
                return {
                    'verb': verb,
                    'noun': noun,
                    'nmod_nouns': nmod_nouns
                }
        
        return None
    
    def _find_verb_by_head(self, noun: Dict, tokens: List[Dict]) -> Optional[Dict]:
        """Найти глагол для существительного по значению spacy_head"""
        noun_head = noun.get('spacy_head')
        if not noun_head:
            return None
        
        # spacy_head содержит локальный индекс SpaCy (0-based)
        # Нам нужно найти токен с spacy_local_index равным noun_head
        # в том же предложении
        noun_sentence_id = noun.get('sentence_id')
        
        for token in tokens:
            token_sentence_id = token.get('sentence_id')
            token_local_index = token.get('spacy_local_index')
            
            # Проверяем, что токен в том же предложении
            if token_sentence_id != noun_sentence_id:
                continue
                
            # Проверяем, что это глагол и его локальный индекс соответствует head
            if (token.get('pos') == 'VERB' and 
                token_local_index is not None and 
                token_local_index == noun_head):
                return token
        
        return None
    
    def _find_nmod_nouns(self, noun: Dict, tokens: List[Dict]) -> List[Dict]:
        """Найти существительные с связью nmod в том же предложении"""
        nmod_nouns = []
        noun_local_index = noun.get('spacy_local_index')
        noun_sentence_id = noun.get('sentence_id')
        
        for token in tokens:
            token_sentence_id = token.get('sentence_id')
            
            # Проверяем, что токен в том же предложении
            if token_sentence_id != noun_sentence_id:
                continue
            
            # Проверяем, что это существительное с зависимостью nmod к нашему существительному
            if (token.get('pos') == 'NOUN' and 
                token.get('spacy_head') == noun_local_index and 
                token.get('spacy_dep') == 'nmod'):
                nmod_nouns.append(token)
        
        return nmod_nouns
    
    def _check_case_match(self, noun: Dict, adjective_features: Dict) -> bool:
        """Проверить совпадение падежей существительного и прилагательного"""
        noun_case = noun.get('feats', {}).get('Case', '')
        adj_case = adjective_features.get('Case', '')
        
        # Проверяем совпадение падежа с учетом взаимозаменяемости именительного и винительного
        if adj_case == 'Nom':
            # Прилагательное в именительном - проверяем именительный или винительный существительного
            case_match = noun_case in ['Nom', 'Acc']
        elif adj_case == 'Acc':
            # Прилагательное в винительном - проверяем именительный или винительный существительного
            case_match = noun_case in ['Nom', 'Acc']
        else:
            # Для других падежей проверяем точное совпадение
            case_match = noun_case == adj_case
        
        return case_match and noun_case != ''
    
    def _create_adjective_replacement(self, verb: Dict, adjective: Dict, noun: Dict, nmod_nouns: List[Dict]) -> str:
        """Создать фразу замены с согласованием"""
        try:
            verb_text = verb.get('text', '')
            adjective_text = adjective.get('text', '')
            noun_text = noun.get('text', '')
            adjective_features = adjective.get('feats', {})
            
            # Создаем замену с помощью morphology_helper
            replacement = morphology_helper.create_replacement_phrase(
                verb=verb_text,
                adjective=adjective_text,
                noun=noun_text,
                adjective_features=adjective_features,
                nmod_nouns=[n.get('text', '') for n in nmod_nouns]
            )
            
            return replacement
            
        except Exception as e:
            logger.error(f"Ошибка при создании фразы замены: {e}")
            # Fallback к простой замене
            return f"{verb.get('text', '')} {adjective.get('text', '')} {noun.get('text', '')}"
    
    def _create_unresolved_dash_marker(self, dash_token_idx: int, tokens: List[Dict]) -> Dict[str, Any]:
        """Создать маркер неразрешенного тире"""
        dash_token = tokens[dash_token_idx]
        
        # Определяем индексы токенов для замены (только тире)
        token_indices = [dash_token_idx]
        
        return {
            "type": "unresolved_dash",
            "text": dash_token.get('text', ''),
            "description": f"Неразрешенное тире: {dash_token.get('text', '')}",
            "confidence": 0.5,
            "needs_llm_resolution": True,
            "dash_position": dash_token.get('start', 0),
            "token_indices": token_indices
        }

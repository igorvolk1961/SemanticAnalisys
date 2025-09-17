from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class NumericalReplacementHandler(BaseReplacementHandler):
    """Обработчик замены тире в числовых выражениях"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, можно ли заменить тире в числовом выражении, и возвращает данные анализа"""
        try:
            # Получаем числительные слева и справа от тире
            left_text, left_numerals, left_tokens = self._get_text_and_numerals_before_punctuation(tokens, dash_token_idx)
            right_text, right_numerals, right_tokens = self._get_text_and_numerals_after_punctuation(tokens, dash_token_idx)
            
            # Проверяем условия для числовой замены
            can_handle = (
                self._has_verbs_in_tokens(left_tokens) and
                self._all_numerals_in_nominative(left_numerals) and
                self._all_numerals_in_nominative(right_numerals) and
                not self._has_verbs_in_tokens(right_tokens)
            )
            
            # Возвращаем результат и данные анализа
            analysis_data = {
                'left_text': left_text,
                'right_text': right_text
            } if can_handle else None
            
            return can_handle, analysis_data
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict, dash_token_idx: int, tokens: List[Dict]) -> Optional[Dict]:
        """Создает замену тире в числовом выражении"""
        if not analysis_data:
            return None
        
        left_text = analysis_data.get('left_text', '')
        right_text = analysis_data.get('right_text', '')
        
        # Создаем замену
        return self._create_numerical_replacement(left_text, right_text, dash_token_idx, tokens)
    
    def _get_text_and_numerals_before_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> tuple:
        """Получает текст и числительные слева от тире до предыдущего знака препинания"""
        text_parts = []
        numerals = []
        all_tokens = []
        
        for i in range(dash_token_idx - 1, -1, -1):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            if self._is_numeral_or_number(token):
                numerals.append(token)
            
            text_parts.insert(0, token.get('text', ''))
            all_tokens.insert(0, token)
        
        return ' '.join(text_parts), numerals, all_tokens
    
    def _get_text_and_numerals_after_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> tuple:
        """Получает текст и числительные справа от тире до следующего знака препинания"""
        text_parts = []
        numerals = []
        all_tokens = []
        
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            if self._is_numeral_or_number(token):
                numerals.append(token)
            
            text_parts.append(token.get('text', ''))
            all_tokens.append(token)
        
        return ' '.join(text_parts), numerals, all_tokens
    
    def _is_numeral_or_number(self, token: Dict) -> bool:
        """Проверяет, является ли токен числительным или числом"""
        pos = token.get('pos', '')
        return pos in ['NUM', 'ADJ'] and self._is_likely_number(token)
    
    def _is_likely_number(self, token: Dict) -> bool:
        """Проверяет, похож ли токен на число"""
        text = token.get('text', '').lower()
        feats = token.get('feats', {})
        
        # Проверяем, что это числительное или прилагательное с числовым значением
        if token.get('pos') == 'NUM':
            return True
        
        if token.get('pos') == 'ADJ':
            # Проверяем граммемы, характерные для числительных
            degree = feats.get('Degree', '')
            return degree in ['Pos', 'Cmp', 'Sup']  # Только положительная степень
        
        return False
    
    def _has_verbs_in_tokens(self, tokens: List[Dict]) -> bool:
        """Проверяет, есть ли глаголы в списке токенов"""
        return any(token.get('pos') == 'VERB' for token in tokens)
    
    def _all_numerals_in_nominative(self, numerals: List[Dict]) -> bool:
        """Проверяет, все ли числительные в именительном падеже"""
        if not numerals:
            return False
        
        for numeral in numerals:
            feats = numeral.get('feats', {})
            case = feats.get('Case', '')
            # Принимаем только именительный и винительный падежи
            if case not in ['Nom', 'Acc']:
                return False
        return True
    
    def _get_replacement_token_indices(self, dash_token_idx: int, tokens: List[Dict], right_text: str) -> List[int]:
        """Определяет индексы токенов, которые нужно заменить"""
        indices = [dash_token_idx]  # Начинаем с тире
        
        # Добавляем токены справа от тире до следующего знака препинания
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            indices.append(i)
        
        return indices
    
    def _create_numerical_replacement(self, left_text: str, right_text: str, dash_token_idx: int, tokens: List[Dict]) -> Dict:
        """Создает замену тире в числовом выражении"""
        # Определяем индексы токенов для замены
        token_indices = self._get_replacement_token_indices(dash_token_idx, tokens, right_text)
        
        return {
            "type": "numerical_replacement",
            "text": f"— {right_text}",
            "replacement": f"равняется {right_text}",
            "needs_llm_resolution": False,
            "description": "Замена тире глаголом 'равняется' в числовом выражении",
            "dash_position": tokens[dash_token_idx].get('start', 0),
            "token_indices": token_indices
        }

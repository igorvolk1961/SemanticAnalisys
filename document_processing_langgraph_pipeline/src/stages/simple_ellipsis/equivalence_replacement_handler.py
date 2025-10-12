from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class EquivalenceReplacementHandler(BaseReplacementHandler):
    """Обработчик замены тире глаголом 'является' для выражений равенства"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, можно ли заменить тире глаголом 'является', и возвращает данные анализа"""
        try:
            # Получаем токены слева и справа от тире
            left_text, left_nouns, left_tokens = self._get_text_and_nouns_before_punctuation(tokens, dash_token_idx)
            right_text, right_nouns, right_tokens = self._get_text_and_nouns_after_punctuation(tokens, dash_token_idx)
            
            # Проверяем условия для замены глаголом
            can_handle = (
                self._has_verbs_in_tokens(left_tokens) and
                self._all_nouns_in_nominative(left_nouns) and
                self._all_nouns_in_nominative(right_nouns) and
                not self._has_verbs_in_tokens(right_tokens)
            )
            
            # Возвращаем результат и данные анализа
            analysis_data = {
                'left_text': left_text,
                'left_nouns': left_nouns,
                'right_text': right_text,
                'right_nouns': right_nouns
            } if can_handle else None
            
            return can_handle, analysis_data
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict, dash_token_idx: int, tokens: List[Dict]) -> Optional[Dict]:
        """Создает замену тире глаголом 'является'"""
        if not analysis_data:
            return None
        
        left_nouns = analysis_data.get('left_nouns', [])
        right_nouns = analysis_data.get('right_nouns', [])
        left_text = analysis_data.get('left_text', '')
        right_text = analysis_data.get('right_text', '')
        
        if not left_nouns or not right_nouns:
            return None
        
        # Выбираем ближайшие существительные к тире
        left_noun = left_nouns[-1]  # Последнее существительное слева
        right_noun = right_nouns[0]  # Первое существительное справа
        
        # Создаем замену
        return self._create_verb_replacement(left_noun, right_noun, left_text, right_text, dash_token_idx, tokens)
    
    def _get_text_and_nouns_before_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> tuple:
        """Получает текст и существительные слева от тире до предыдущего знака препинания"""
        text_parts = []
        nouns = []
        all_tokens = []
        
        for i in range(dash_token_idx - 1, -1, -1):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            if pos == 'NOUN':
                nouns.append(token)
            
            text_parts.insert(0, token.get('text', ''))
            all_tokens.insert(0, token)
        
        return ' '.join(text_parts), nouns, all_tokens
    
    def _get_text_and_nouns_after_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> tuple:
        """Получает текст и существительные справа от тире до следующего знака препинания"""
        text_parts = []
        nouns = []
        all_tokens = []
        
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            if pos == 'NOUN':
                nouns.append(token)
            
            text_parts.append(token.get('text', ''))
            all_tokens.append(token)
        
        return ' '.join(text_parts), nouns, all_tokens
    
    def _has_verbs_in_tokens(self, tokens: List[Dict]) -> bool:
        """Проверяет, есть ли глаголы в списке токенов"""
        return any(token.get('pos') == 'VERB' for token in tokens)
    
    def _all_nouns_in_nominative(self, nouns: List[Dict]) -> bool:
        """Проверяет, все ли существительные в именительном падеже"""
        if not nouns:
            return False
        
        for noun in nouns:
            feats = noun.get('feats', {})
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
    
    def _create_verb_replacement(self, left_noun: Dict, right_noun: Dict, left_text: str, right_text: str, dash_token_idx: int, tokens: List[Dict]) -> Dict:
        """Создает замену тире глаголом 'является'"""
        # Определяем число глагола по числу левого существительного
        left_feats = left_noun.get('feats', {})
        number = left_feats.get('Number', 'Sing')
        
        # Создаем глагол в нужном числе
        verb_text = "является" if number == 'Sing' else "являются"
        
        # Согласовываем правое существительное в творительном падеже
        right_noun_text = right_noun.get('text', '')
        right_noun_instrumental = self.morphology_helper.inflect_word(
            right_noun_text, 
            case='Instr', 
            number=number
        )
        
        # Формируем результат
        text_with_noun = f"— {right_text}"
        replacement_with_noun = f"{verb_text} {right_noun_instrumental}"
        
        # Определяем индексы токенов для замены
        token_indices = self._get_replacement_token_indices(dash_token_idx, tokens, right_text)
        
        return {
            "type": "verb_replacement",
            "text": text_with_noun,
            "replacement": replacement_with_noun,
            "needs_llm_resolution": True,
            "description": f"Замена тире глаголом '{verb_text}'",
            "dash_position": tokens[dash_token_idx].get('start', 0),
            "token_indices": token_indices
        }
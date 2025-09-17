from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class VerbReplacementHandler(BaseReplacementHandler):
    """Обработчик замены тире глаголом, согласованным с существительным"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, можно ли заменить тире глаголом, и возвращает данные анализа"""
        try:
            # Получаем sentence_id для тире
            sentence_id = self._get_sentence_id_for_token(tokens, dash_token_idx)
            
            # Получаем токены слева от тире в том же предложении
            left_text, left_tokens = self._get_text_before_punctuation_in_sentence(tokens, dash_token_idx, sentence_id)
            
            # Ищем первое существительное перед тире в том же предложении
            noun = self._find_first_noun_before_dash_in_sentence(left_tokens, sentence_id)
            if not noun:
                return False, None
            
            # Ищем глагол - сначала в том же предложении, затем в предыдущем
            verb = self._find_verb_for_dash(tokens, dash_token_idx, sentence_id)
            if not verb:
                return False, None
            
            # Возвращаем результат и данные анализа
            analysis_data = {
                'verb': verb,
                'noun': noun,
                'left_text': left_text
            }
            
            return True, analysis_data
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict, dash_token_idx: int, tokens: List[Dict]) -> Optional[Dict]:
        """Создает замену тире согласованным глаголом"""
        if not analysis_data:
            return None
        
        verb = analysis_data.get('verb')
        noun = analysis_data.get('noun')
        left_text = analysis_data.get('left_text', '')
        
        if not verb or not noun:
            return None
        
        # Согласовываем глагол с существительным
        noun_feats = noun.get('feats', {})
        noun_number = noun_feats.get('Number', 'Sing')
        noun_gender = noun_feats.get('Gender', '')
        
        # Согласовываем глагол по числу и роду
        verb_text = verb.get('text', '')
        verb_feats = verb.get('feats', {})
        
        # Создаем согласованный глагол
        agreed_verb = self.morphology_helper.inflect_verb(
            verb_text,
            number=noun_number
        )
        
        # Определяем индексы токенов для замены
        token_indices = self._get_replacement_token_indices(dash_token_idx, tokens, left_text)
        
        # Формируем результат
        return {
            "type": "verb_replacement",
            "text": f"— {left_text}",
            "replacement": f"{agreed_verb} {left_text}",
            "needs_llm_resolution": True,
            "description": f"Замена тире согласованным глаголом '{agreed_verb}'",
            "dash_position": tokens[dash_token_idx].get('start', 0),
            "token_indices": token_indices
        }
    
    def _get_replacement_token_indices(self, dash_token_idx: int, tokens: List[Dict], left_text: str) -> List[int]:
        """Определяет индексы токенов, которые нужно заменить"""
        indices = [dash_token_idx]  # Начинаем с тире
        
        # Добавляем токены справа от тире до конца правой части
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            indices.append(i)
        
        return indices
    
    def _get_text_before_punctuation_in_sentence(self, tokens: List[Dict], dash_token_idx: int, sentence_id: int) -> Tuple[str, List[Dict]]:
        """Получает текст и токены слева от тире до предыдущего знака препинания в том же предложении"""
        text_parts = []
        all_tokens = []
        
        for i in range(dash_token_idx - 1, -1, -1):
            token = tokens[i]
            
            # Проверяем, что токен в том же предложении
            if token.get('sentence_id') != sentence_id:
                break
                
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            text_parts.insert(0, token.get('text', ''))
            all_tokens.insert(0, token)
        
        return ' '.join(text_parts), all_tokens
    
    def _find_verb_for_dash(self, tokens: List[Dict], dash_token_idx: int, sentence_id: int) -> Optional[Dict]:
        """Находит глагол для тире - сначала в том же предложении, затем в предыдущем"""
        # Сначала ищем глагол в том же предложении перед тире
        for i in range(dash_token_idx - 1, -1, -1):
            token = tokens[i]
            if token.get('sentence_id') != sentence_id:
                break
            if token.get('pos') == 'VERB':
                return token
        
        # Если не нашли в том же предложении, ищем в предыдущем предложении
        if sentence_id > 0:
            prev_sentence_id = sentence_id - 1
            for i in range(len(tokens) - 1, -1, -1):
                token = tokens[i]
                if token.get('sentence_id') == prev_sentence_id:
                    if token.get('pos') == 'VERB':
                        return token
                elif token.get('sentence_id') < prev_sentence_id:
                    break
        
        return None
    
    def _find_first_noun_before_dash_in_sentence(self, left_tokens: List[Dict], sentence_id: int) -> Optional[Dict]:
        """Находит первое существительное перед тире в том же предложении"""
        for token in reversed(left_tokens):  # Ищем справа налево (ближайшее к тире)
            # Проверяем, что токен в том же предложении
            if token.get('sentence_id') != sentence_id:
                continue
            if token.get('pos') == 'NOUN':
                return token
        return None
    

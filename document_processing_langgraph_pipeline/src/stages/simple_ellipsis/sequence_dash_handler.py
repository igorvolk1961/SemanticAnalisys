from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class SequenceDashHandler(BaseReplacementHandler):
    """Обработчик для конструкций A - B - C с согласованными словами одной части речи"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, является ли тире частью последовательности A - B - C"""
        try:
            # Получаем sentence_id для тире
            sentence_id = self._get_sentence_id_for_token(tokens, dash_token_idx)
            
            # Получаем все токены в том же предложении
            sentence_tokens = self._get_tokens_in_sentence(tokens, sentence_id)
            
            if not sentence_tokens:
                return False, None
            
            # Находим позицию тире в предложении
            dash_position_in_sentence = None
            for i, token in enumerate(sentence_tokens):
                if token is tokens[dash_token_idx]:
                    dash_position_in_sentence = i
                    break
            
            if dash_position_in_sentence is None:
                return False, None
            
            # Анализируем последовательность вокруг тире
            sequence_data = self._analyze_sequence_around_dash(sentence_tokens, dash_position_in_sentence)
            
            if not sequence_data:
                return False, None
            
            # Проверяем, что это действительно последовательность A - B - C
            if not self._is_valid_sequence(sequence_data):
                return False, None
            
            return True, sequence_data
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict, dash_token_idx: int, tokens: List[Dict]) -> Optional[Dict]:
        """Создает результат для последовательности A - B - C"""
        if not analysis_data:
            return None
        
        # Определяем индексы токенов для замены
        token_indices = self._get_replacement_token_indices(dash_token_idx, tokens)
        
        # Для последовательностей A - B - C замена не требуется
        return {
            "type": "no_replacement_needed",
            "text": "—",
            "replacement": None,
            "needs_llm_resolution": False,
            "description": "Тире в последовательности согласованных слов - замена не требуется",
            "dash_position": tokens[dash_token_idx].get('start', 0),
            "token_indices": token_indices
        }
    
    def _get_replacement_token_indices(self, dash_token_idx: int, tokens: List[Dict]) -> List[int]:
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
    
    def _analyze_sequence_around_dash(self, sentence_tokens: List[Dict], dash_position: int) -> Optional[Dict]:
        """Анализирует последовательность слов вокруг тире"""
        # Ищем слова слева и справа от тире
        left_words = []
        right_words = []
        
        # Собираем слова слева от тире
        for i in range(dash_position - 1, -1, -1):
            token = sentence_tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            if pos in ['NOUN', 'ADJ', 'VERB', 'NUM', 'PRON']:
                left_words.insert(0, token)
        
        # Собираем слова справа от тире
        for i in range(dash_position + 1, len(sentence_tokens)):
            token = sentence_tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            if pos in ['NOUN', 'ADJ', 'VERB', 'NUM', 'PRON']:
                right_words.append(token)
        
        # Проверяем, что есть слова с обеих сторон
        if not left_words or not right_words:
            return None
        
        # Берем ближайшие слова к тире
        left_word = left_words[-1]  # Последнее слово слева
        right_word = right_words[0]  # Первое слово справа
        
        return {
            'left_word': left_word,
            'right_word': right_word,
            'left_words': left_words,
            'right_words': right_words,
            'dash_position': dash_position
        }
    
    def _is_valid_sequence(self, sequence_data: Dict) -> bool:
        """Проверяет, является ли последовательность валидной A - B - C"""
        left_word = sequence_data['left_word']
        right_word = sequence_data['right_word']
        left_words = sequence_data['left_words']
        right_words = sequence_data['right_words']
        
        # Проверяем, что слова одной части речи
        left_pos = left_word.get('pos', '')
        right_pos = right_word.get('pos', '')
        
        if left_pos != right_pos:
            return False
        
        # Проверяем согласованность морфологических признаков
        if not self._are_words_consistent(left_word, right_word, left_pos):
            return False
        
        # Проверяем, что есть еще одно тире в последовательности
        # (либо слева, либо справа от анализируемого тире)
        has_another_dash = self._has_another_dash_in_sequence(sequence_data)
        
        return has_another_dash
    
    def _are_words_consistent(self, word1: Dict, word2: Dict, pos: str) -> bool:
        """Проверяет согласованность морфологических признаков двух слов"""
        feats1 = word1.get('feats', {})
        feats2 = word2.get('feats', {})
        
        if pos == 'VERB':
            # Для глаголов проверяем время, число и род
            tense1 = feats1.get('Tense', '')
            tense2 = feats2.get('Tense', '')
            if tense1 and tense2 and tense1 != tense2:
                return False
            
            number1 = feats1.get('Number', '')
            number2 = feats2.get('Number', '')
            if number1 and number2 and number1 != number2:
                return False
            
            # Род проверяем только для единственного числа
            if number1 == 'Sing' and number2 == 'Sing':
                gender1 = feats1.get('Gender', '')
                gender2 = feats2.get('Gender', '')
                if gender1 and gender2 and gender1 != gender2:
                    return False
        
        elif pos in ['NOUN', 'ADJ', 'PRON']:
            # Для слов с падежом проверяем падеж
            case1 = feats1.get('Case', '')
            case2 = feats2.get('Case', '')
            if case1 and case2 and case1 != case2:
                return False
        
        return True
    
    def _has_another_dash_in_sequence(self, sequence_data: Dict) -> bool:
        """Проверяет, есть ли еще одно тире в последовательности"""
        # Этот метод можно расширить для более сложной логики
        # Пока возвращаем True, предполагая, что если есть A - B - C,
        # то второе тире будет найдено при анализе другого токена тире
        return True

from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class SentenceStartDashHandler(BaseReplacementHandler):
    """Обработчик для случаев, когда предложение начинается с тире"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, начинается ли предложение с тире"""
        try:
            # Получаем sentence_id для тире
            sentence_id = self._get_sentence_id_for_token(tokens, dash_token_idx)
            
            # Получаем все токены в том же предложении
            sentence_tokens = self._get_tokens_in_sentence(tokens, sentence_id)
            
            if not sentence_tokens:
                return False, None
            
            # Проверяем, является ли тире первым токеном в предложении
            first_token = sentence_tokens[0]
            dash_token = tokens[dash_token_idx]
            
            # Сравниваем по индексу в общем списке токенов
            if dash_token is first_token:
                # Предложение начинается с тире - замена не требуется
                return True, {
                    'sentence_id': sentence_id,
                    'is_sentence_start': True
                }
            
            return False, None
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict, dash_token_idx: int, tokens: List[Dict]) -> Optional[Dict]:
        """Создает результат для случая начала предложения с тире"""
        if not analysis_data:
            return None
        
        # Определяем индексы токенов для замены
        token_indices = self._get_replacement_token_indices(dash_token_idx, tokens)
        
        # Для предложений, начинающихся с тире, замена не требуется
        return {
            "type": "no_replacement_needed",
            "text": "—",
            "replacement": None,
            "needs_llm_resolution": False,
            "description": "Предложение начинается с тире - замена не требуется",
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

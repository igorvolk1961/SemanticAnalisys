from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class CompoundWordDashHandler(BaseReplacementHandler):
    """Обработчик для составных слов с тире"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, является ли тире частью составного слова"""
        try:
            # Проверяем, что тире является частью составного слова
            if dash_token_idx > 0 and dash_token_idx < len(tokens) - 1:
                prev_token = tokens[dash_token_idx - 1]
                next_token = tokens[dash_token_idx + 1]
                
                # Проверяем, что нет пробелов между токенами
                # (это означает, что тире является частью составного слова)
                prev_end = prev_token.get('end', 0)
                dash_start = tokens[dash_token_idx].get('start', 0)
                dash_end = tokens[dash_token_idx].get('end', 0)
                next_start = next_token.get('start', 0)
                
                if (prev_end == dash_start and dash_end == next_start):
                    return True, {'is_compound': True}
            
            return False, None
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict, dash_token_idx: int, tokens: List[Dict]) -> Optional[Dict]:
        """Создает результат для составного слова с тире"""
        if not analysis_data:
            return None
        
        # Определяем индексы токенов для замены
        token_indices = self._get_replacement_token_indices(dash_token_idx, tokens)
        
        # Для составных слов с тире замена не требуется
        return {
            "type": "no_replacement_needed",
            "text": "—",
            "replacement": None,
            "needs_llm_resolution": False,
            "description": "Тире в составном слове - замена не требуется",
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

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
    
    def _create_replacement(self, analysis_data: Dict) -> Optional[Dict]:
        """Создает результат для составного слова с тире"""
        if not analysis_data:
            return None
        
        # Для составных слов с тире замена не требуется
        return {
            "type": "no_replacement_needed",
            "text": "—",
            "replacement": None,
            "needs_llm_resolution": False,
            "description": "Тире в составном слове - замена не требуется"
        }

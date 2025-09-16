from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class DialogueDashHandler(BaseReplacementHandler):
    """Обработчик для диалоговых тире"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, является ли тире диалоговым"""
        try:
            # Проверяем, есть ли кавычка или запятая перед тире
            if dash_token_idx > 0:
                prev_token = tokens[dash_token_idx - 1]
                prev_text = prev_token.get('text', '')
                
                if prev_text in ['"', "'", ',']:
                    return True, {'is_dialogue': True}
            
            return False, None
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict) -> Optional[Dict]:
        """Создает результат для диалогового тире"""
        if not analysis_data:
            return None
        
        # Для диалоговых тире замена не требуется
        return {
            "type": "no_replacement_needed",
            "text": "—",
            "replacement": None,
            "needs_llm_resolution": False,
            "description": "Диалоговое тире - замена не требуется"
        }

from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class MathDashHandler(BaseReplacementHandler):
    """Обработчик для математических выражений и временных интервалов"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, является ли тире частью математического выражения"""
        try:
            # Проверяем, есть ли числа до и после тире
            if dash_token_idx > 0 and dash_token_idx < len(tokens) - 1:
                prev_token = tokens[dash_token_idx - 1]
                next_token = tokens[dash_token_idx + 1]
                
                prev_text = prev_token.get('text', '')
                next_text = next_token.get('text', '')
                
                # Проверяем, что это числа или числовые выражения
                if self._is_number_or_math(prev_text) and self._is_number_or_math(next_text):
                    return True, {'is_math': True}
            
            return False, None
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict) -> Optional[Dict]:
        """Создает результат для математического тире"""
        if not analysis_data:
            return None
        
        # Для математических тире замена не требуется
        return {
            "type": "no_replacement_needed",
            "text": "—",
            "replacement": None,
            "needs_llm_resolution": False,
            "description": "Математическое/временное тире - замена не требуется"
        }
    
    def _is_number_or_math(self, text: str) -> bool:
        """Проверяет, является ли текст числом или математическим выражением"""
        if not text:
            return False
        
        # Убираем возможные разделители
        cleaned_text = text.replace('.', '').replace(',', '').replace(':', '')
        
        # Проверяем, что это число
        if cleaned_text.isdigit():
            return True
        
        # Проверяем математические переменные
        if text in ['x', 'y', 'z', 'a', 'b', 'c']:
            return True
        
        # Проверяем время (формат HH:MM)
        if ':' in text and len(text.split(':')) == 2:
            parts = text.split(':')
            if all(part.isdigit() for part in parts):
                return True
        
        # Проверяем десятичные числа
        try:
            float(text.replace(',', '.'))
            return True
        except ValueError:
            pass
        
        return False

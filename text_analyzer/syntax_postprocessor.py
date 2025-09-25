"""
Модуль для постобработки синтаксического дерева
Выполняет упрощение структуры дерева для токенов с отношениями conj и parataxis
"""

from typing import Dict, List
from src.utils.logger import setup_logger


class SyntaxPostprocessor:
    """Класс для постобработки синтаксического дерева"""
    
    def __init__(self):
        self.logger = setup_logger(__name__)
    
    def postprocess_syntax_tree(self, tokens: Dict) -> Dict:
        """
        Выполняет постобработку синтаксического дерева
        
        Args:
            tokens: Словарь токенов с синтаксической информацией
            
        Returns:
            Обновленный словарь токенов
        """
        self.logger.info("=== Постобработка синтаксического дерева ===")
        
        # Создаем копию токенов для изменения
        processed_tokens = tokens.copy()
        
        # Проходим по всем токенам
        for token_id, token_data in processed_tokens.items():
            syntax_info = token_data.get('syntax', {})
            relation = syntax_info.get('relation', '')
            head_id = syntax_info.get('head_id', 0)
            
            # Приводим relation к строчным буквам
            if relation:
                token_data['syntax']['relation'] = relation.lower()
                self.logger.debug(f"Приведен к строчным: {token_id}: {relation} -> {relation.lower()}")
            
            # Проверяем, является ли отношение conj или parataxis
            if relation in ['conj', 'parataxis']:
                # Находим головной токен
                head_token_id = f"t_{head_id}" if head_id > 0 else None
                
                if head_token_id and head_token_id in processed_tokens:
                    head_token = processed_tokens[head_token_id]
                    head_syntax = head_token.get('syntax', {})
                    
                    # Заменяем тип отношения и head_id на значения головного токена
                    token_data['syntax']['relation'] = head_syntax.get('relation', relation)
                    token_data['syntax']['head_id'] = head_syntax.get('head_id', head_id)
                    token_data['syntax']['head_text'] = head_syntax.get('head_text', syntax_info.get('head_text', ''))
                    
                    self.logger.debug(f"Обновлен токен {token_id}: {relation} -> {head_syntax.get('relation', relation)}")
        
        self.logger.info("Постобработка синтаксического дерева завершена")
        return processed_tokens
    
    def postprocess_sentences(self, sentences: Dict, tokens: Dict) -> Dict:
        """
        Постобработка предложений с учетом изменений в токенах
        
        Args:
            sentences: Словарь предложений
            tokens: Словарь токенов
            
        Returns:
            Обновленный словарь предложений
        """
        # Здесь можно добавить дополнительную логику для предложений
        # если потребуется обновление информации о предложениях
        return sentences 
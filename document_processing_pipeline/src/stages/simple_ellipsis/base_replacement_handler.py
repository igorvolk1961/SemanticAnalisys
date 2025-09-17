import sys
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any, Tuple

# Добавляем путь к модулю src
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.utils.morphology_utils import MorphologyHelper


class BaseReplacementHandler(ABC):
    """Базовый класс для обработчиков замен тире"""
    
    def __init__(self, morphology_helper: MorphologyHelper):
        self.morphology_helper = morphology_helper
    
    def analyze(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Optional[Dict]:
        """
        Анализирует тире и возвращает результат замены, если возможно
        
        Args:
            tokens: Список всех токенов
            dash_token_idx: Индекс токена с тире
            sentences: Список предложений
            
        Returns:
            Dict: Результат замены или None, если замена невозможна
        """
        # Выполняем анализ и проверку в одном вызове
        can_handle, analysis_data = self._can_handle_with_data(tokens, dash_token_idx, sentences)
        
        if not can_handle:
            return None
        
        # Создаем замену на основе данных анализа
        return self._create_replacement(analysis_data, dash_token_idx, tokens)
    
    @abstractmethod
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """
        Проверяет, может ли обработчик обработать случай, и возвращает данные анализа
        
        Args:
            tokens: Список всех токенов
            dash_token_idx: Индекс токена с тире
            sentences: Список предложений
            
        Returns:
            Tuple[bool, Optional[Dict]]: (может_обработать, данные_анализа)
        """
        pass
    
    @abstractmethod
    def _create_replacement(self, analysis_data: Dict, dash_token_idx: int, tokens: List[Dict]) -> Optional[Dict]:
        """
        Создает результат замены на основе данных анализа
        
        Args:
            analysis_data: Данные, полученные при анализе
            dash_token_idx: Индекс токена с тире
            tokens: Список всех токенов
            
        Returns:
            Dict: Результат замены или None
        """
        pass
    
    def _get_sentence_id_for_token(self, tokens: List[Dict], token_idx: int) -> int:
        """Получает sentence_id для токена по его индексу"""
        if token_idx < len(tokens):
            return tokens[token_idx].get('sentence_id', 0)
        return 0
    
    def _get_tokens_in_sentence(self, tokens: List[Dict], sentence_id: int) -> List[Dict]:
        """Получает все токены в указанном предложении"""
        return [token for token in tokens if token.get('sentence_id') == sentence_id]
    
    def _find_token_by_spacy_head(self, tokens: List[Dict], sentence_id: int, spacy_head: int) -> Optional[Dict]:
        """Находит токен по spacy_head в указанном предложении"""
        sentence_tokens = self._get_tokens_in_sentence(tokens, sentence_id)
        for token in sentence_tokens:
            if token.get('spacy_local_index') == spacy_head:
                return token
        return None

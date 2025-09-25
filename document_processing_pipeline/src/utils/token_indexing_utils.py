"""
Утилиты для эффективного индексирования токенов
"""
from typing import List, Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def create_token_indexes(tokens: List[Dict[str, Any]]) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Создает индексы для быстрого поиска токенов
    
    Args:
        tokens: Список токенов для индексирования
        
    Returns:
        Tuple[tokens_by_id, tokens_by_spacy_index]
    """
    tokens_by_id: Dict[int, Dict[str, Any]] = {}
    tokens_by_spacy_index: Dict[str, Dict[str, Any]] = {}
    
    for token in tokens:
        # Индекс по id
        id = _extract_id(token)
        if id is not None:
            tokens_by_id[id] = token
        
        # Индекс по spacy_index с учетом номера предложения
        spacy_index = token.get('spacy_index')
        sentence_id = token.get('sentence_id')
        if spacy_index is not None and sentence_id is not None:
            # Используем строковый ключ для совместимости с JSON
            key = f"{sentence_id}_{spacy_index}"
            tokens_by_spacy_index[key] = token
    
    return tokens_by_id, tokens_by_spacy_index


def _extract_id(token: Dict[str, Any]) -> Optional[int]:
    """Извлекает id из токена"""
    id = token.get('id', '0')
    if isinstance(id, str) and '_' in id:
        try:
            return int(id.split('_')[1])
        except (ValueError, IndexError):
            logger.warning(f"Не удалось извлечь id из '{id}'")
            return None
    elif isinstance(id, (int, str)):
        try:
            return int(id)
        except ValueError:
            logger.warning(f"Не удалось преобразовать id '{id}' в int")
            return None
    return None


def get_token_by_id(tokens_by_id: Dict[int, Dict[str, Any]], id: int) -> Optional[Dict[str, Any]]:
    """Получает токен по id за O(1)"""
    return tokens_by_id.get(id)




def create_linguistic_analysis_result_with_indexes(tokens: List[Dict[str, Any]], 
                                                 sentences: List[Dict[str, Any]], 
                                                 **kwargs) -> 'LinguisticAnalysisResult':
    """
    Создает LinguisticAnalysisResult с автоматически созданными индексами
    
    Args:
        tokens: Список токенов
        sentences: Список предложений
        **kwargs: Дополнительные параметры для LinguisticAnalysisResult
        
    Returns:
        LinguisticAnalysisResult с индексами
    """
    from fragment_models.fragment_processing_stages import LinguisticAnalysisResult
    
    # Создаем индексы
    tokens_by_id, tokens_by_spacy_index = create_token_indexes(tokens)
    
    # Создаем результат
    return LinguisticAnalysisResult(
        tokens=tokens,
        sentences=sentences,
        tokens_by_id=tokens_by_id,
        tokens_by_spacy_index=tokens_by_spacy_index,
        **kwargs
    )


def load_linguistic_analysis_result_from_cache(cached_data: Dict[str, Any]) -> 'LinguisticAnalysisResult':
    """
    Загружает LinguisticAnalysisResult из кэша
    
    Args:
        cached_data: Данные из кэша
        
    Returns:
        LinguisticAnalysisResult (индексы создаются динамически при обращении)
    """
    from fragment_models.fragment_processing_stages import LinguisticAnalysisResult
    
    # Создаем объект из кэша
    result = LinguisticAnalysisResult(**cached_data)
    
    return result


# Удален класс TokenIndexer - используем только функции

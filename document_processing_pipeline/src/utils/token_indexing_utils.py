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
        Tuple[tokens_by_global_id, tokens_by_spacy_index]
    """
    tokens_by_global_id: Dict[int, Dict[str, Any]] = {}
    tokens_by_spacy_index: Dict[str, Dict[str, Any]] = {}
    
    for token in tokens:
        # Индекс по global_id
        global_id = _extract_global_id(token)
        if global_id is not None:
            tokens_by_global_id[global_id] = token
        
        # Индекс по spacy_index с учетом номера предложения
        spacy_index = token.get('spacy_index')
        sentence_id = token.get('sentence_id')
        if spacy_index is not None and sentence_id is not None:
            # Используем строковый ключ для совместимости с JSON
            key = f"{sentence_id}_{spacy_index}"
            tokens_by_spacy_index[key] = token
    
    return tokens_by_global_id, tokens_by_spacy_index


def _extract_global_id(token: Dict[str, Any]) -> Optional[int]:
    """Извлекает global_id из токена"""
    global_id = token.get('global_id', '1')
    if isinstance(global_id, str) and '_' in global_id:
        try:
            return int(global_id.split('_')[1])
        except (ValueError, IndexError):
            logger.warning(f"Не удалось извлечь global_id из '{global_id}'")
            return None
    elif isinstance(global_id, (int, str)):
        try:
            return int(global_id)
        except ValueError:
            logger.warning(f"Не удалось преобразовать global_id '{global_id}' в int")
            return None
    return None


def get_token_by_global_id(tokens_by_global_id: Dict[int, Dict[str, Any]], global_id: int) -> Optional[Dict[str, Any]]:
    """Получает токен по global_id за O(1)"""
    return tokens_by_global_id.get(global_id)


def get_token_by_spacy_index(tokens_by_spacy_index: Dict[str, Dict[str, Any]], 
                                 spacy_index: int, sentence_id: int = None) -> Optional[Dict[str, Any]]:
    """
    Получает токен по spacy_index за O(1)
    
    Args:
        tokens_by_spacy_index: Индекс токенов по "sentence_id_spacy_index"
        spacy_index: Глобальный индекс токена в документе SpaCy
        sentence_id: ID предложения (опционально, если не указан, ищет по всем предложениям)
        
    Returns:
        Токен или None, если не найден
    """
    if sentence_id is not None:
        key = f"{sentence_id}_{spacy_index}"
        return tokens_by_spacy_index.get(key)
    else:
        # Если sentence_id не указан, ищем по всем предложениям
        for key, token in tokens_by_spacy_index.items():
            if key.endswith(f"_{spacy_index}"):
                return token
        return None


def get_head_token_by_spacy_head(tokens_by_spacy_index: Dict[str, Dict[str, Any]], 
                                spacy_head: int, sentence_id: int = None) -> Optional[Dict[str, Any]]:
    """
    Получает токен-голову по spacy_head за O(1)
    
    Args:
        tokens_by_spacy_index: Индекс токенов по "sentence_id_spacy_index"
        spacy_head: Глобальный индекс головного токена в документе SpaCy
        sentence_id: ID предложения (опционально, если не указан, ищет по всем предложениям)
        
    Returns:
        Токен-голова или None, если не найден
    """
    return get_token_by_spacy_index(tokens_by_spacy_index, spacy_head, sentence_id)


def get_head_global_id_by_spacy_head(tokens_by_spacy_index: Dict[str, Dict[str, Any]], 
                                    tokens_by_global_id: Dict[int, Dict[str, Any]], 
                                    spacy_head: int, sentence_id: int = None) -> Optional[int]:
    """
    Получает global_id головного токена по spacy_head за O(1)
    
    Args:
        tokens_by_spacy_index: Индекс токенов по "sentence_id_spacy_index"
        tokens_by_global_id: Индекс токенов по global_id
        spacy_head: Глобальный индекс головного токена в документе SpaCy
        sentence_id: ID предложения (опционально, если не указан, ищет по всем предложениям)
        
    Returns:
        global_id головного токена или None, если не найден
    """
    head_token = get_head_token_by_spacy_head(tokens_by_spacy_index, spacy_head, sentence_id)
    if head_token:
        return _extract_global_id(head_token)
    return None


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
    tokens_by_global_id, tokens_by_spacy_index = create_token_indexes(tokens)
    
    # Создаем результат
    return LinguisticAnalysisResult(
        tokens=tokens,
        sentences=sentences,
        tokens_by_global_id=tokens_by_global_id,
        tokens_by_spacy_index=tokens_by_spacy_index,
        **kwargs
    )


def load_linguistic_analysis_result_from_cache(cached_data: Dict[str, Any]) -> 'LinguisticAnalysisResult':
    """
    Загружает LinguisticAnalysisResult из кэша с автоматическим созданием индексов
    
    Args:
        cached_data: Данные из кэша
        
    Returns:
        LinguisticAnalysisResult с индексами
    """
    from fragment_models.fragment_processing_stages import LinguisticAnalysisResult
    
    # Создаем объект из кэша
    result = LinguisticAnalysisResult(**cached_data)
    
    # Если индексы отсутствуют или пусты, создаем их заново
    if not result.tokens_by_global_id or not result.tokens_by_spacy_index:
        logger.info("Индексы токенов отсутствуют в кэше, создаем их заново")
        result.tokens_by_global_id, result.tokens_by_spacy_index = create_token_indexes(result.tokens)
    
    return result


# Удален класс TokenIndexer - используем только функции

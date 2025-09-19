"""
Утилиты для работы с результатами лингвистического анализа.
Обеспечивают доступ к актуальным результатам с учетом обновлений на этапах text_update и special_processing.
"""

from typing import List, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from fragment_models.fragment_processing_stages import FragmentProcessingState


def get_linguistic_analysis(state: 'FragmentProcessingState') -> 'LinguisticAnalysisResult':
    """
    Получает актуальные результаты лингвистического анализа.
    Приоритет: special_processing -> text_update -> оригинальные результаты.
    """
    # Сначала проверяем результаты специальной обработки
    if hasattr(state, 'special_processing') and state.special_processing is not None:
        return state.special_processing
    
    # Затем проверяем результаты обновления текста
    if hasattr(state, 'updated_linguistic_analysis') and state.updated_linguistic_analysis is not None:
        return state.updated_linguistic_analysis
    
    # В крайнем случае возвращаем оригинальные результаты
    return state.linguistic_analysis


def get_tokens(state: 'FragmentProcessingState') -> List[Dict]:
    """
    Получает актуальный список токенов.
    Приоритет: special_processing -> text_update -> оригинальные токены.
    """
    linguistic_analysis = get_linguistic_analysis(state)
    return linguistic_analysis.tokens


def get_sentences(state: 'FragmentProcessingState') -> List[Dict]:
    """
    Получает актуальный список предложений.
    Приоритет: special_processing -> text_update -> оригинальные предложения.
    """
    linguistic_analysis = get_linguistic_analysis(state)
    return linguistic_analysis.sentences


def get_current_text(state: 'FragmentProcessingState') -> str:
    """
    Получает актуальный текст фрагмента.
    Приоритет: special_processing -> text_update -> оригинальный текст.
    """
    # Сначала проверяем результаты специальной обработки
    if hasattr(state, 'special_processing') and state.special_processing is not None:
        # Если есть специальная обработка, получаем текст из токенов
        tokens = state.special_processing.tokens
        if tokens:
            # Сортируем токены по позиции и объединяем в текст
            sorted_tokens = sorted(tokens, key=lambda t: t.get('spacy_local_index', 0))
            return ' '.join(token.get('text', '') for token in sorted_tokens if token.get('text'))
    
    # Затем проверяем результаты обновления текста
    if hasattr(state, 'updated_text') and state.updated_text is not None:
        return state.updated_text
    
    # В крайнем случае возвращаем оригинальный текст
    return state.content

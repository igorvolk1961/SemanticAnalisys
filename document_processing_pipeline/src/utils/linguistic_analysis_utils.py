"""
Утилиты для работы с результатами лингвистического анализа.
Обеспечивают доступ к актуальным результатам с учетом обновлений на этапе text_update.
"""

from typing import List, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from fragment_models.fragment_processing_stages import FragmentProcessingState


def get_linguistic_analysis(state: 'FragmentProcessingState') -> 'LinguisticAnalysisResult':
    """
    Получает актуальные результаты лингвистического анализа.
    Если текст был обновлен на этапе text_update, возвращает обновленные результаты.
    Иначе возвращает оригинальные результаты.
    """
    if hasattr(state, 'updated_linguistic_analysis') and state.updated_linguistic_analysis is not None:
        return state.updated_linguistic_analysis
    else:
        return state.linguistic_analysis


def get_tokens(state: 'FragmentProcessingState') -> List[Dict]:
    """
    Получает актуальный список токенов.
    Если текст был обновлен на этапе text_update, возвращает обновленные токены.
    Иначе возвращает оригинальные токены.
    """
    linguistic_analysis = get_linguistic_analysis(state)
    return linguistic_analysis.tokens


def get_sentences(state: 'FragmentProcessingState') -> List[Dict]:
    """
    Получает актуальный список предложений.
    Если текст был обновлен на этапе text_update, возвращает обновленные предложения.
    Иначе возвращает оригинальные предложения.
    """
    linguistic_analysis = get_linguistic_analysis(state)
    return linguistic_analysis.sentences


def get_current_text(state: 'FragmentProcessingState') -> str:
    """
    Получает актуальный текст фрагмента.
    Если текст был обновлен на этапе text_update, возвращает обновленный текст.
    Иначе возвращает оригинальный текст.
    """
    if hasattr(state, 'updated_text') and state.updated_text is not None:
        return state.updated_text
    else:
        return state.content

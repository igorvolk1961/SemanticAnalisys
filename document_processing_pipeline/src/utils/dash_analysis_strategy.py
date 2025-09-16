"""
Утилиты для выбора стратегии анализа тире
"""

from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Конфигурация модели для анализа"""
    context_size: int
    max_tokens_per_request: int = 1000
    batch_threshold_dashes: int = 3
    batch_threshold_context_ratio: float = 0.3


class DashAnalysisStrategy:
    """Класс для выбора стратегии анализа тире"""
    
    def __init__(self, model_config: ModelConfig):
        self.model_config = model_config
    
    def should_use_batch_analysis(self, fragment_text: str, dash_positions: List[int]) -> bool:
        """
        Определяет, следует ли использовать batch анализ
        
        Args:
            fragment_text: Текст фрагмента
            dash_positions: Позиции тире в тексте
            
        Returns:
            True если нужно использовать batch анализ
        """
        dash_count = len(dash_positions)
        text_length = len(fragment_text)
        
        # Проверяем количество тире
        if dash_count > self.model_config.batch_threshold_dashes:
            return False
        
        # Проверяем размер текста относительно контекстного окна
        context_ratio = text_length / self.model_config.context_size
        if context_ratio > self.model_config.batch_threshold_context_ratio:
            return False
        
        # Проверяем, что текст не слишком длинный для одного запроса
        if text_length > self.model_config.max_tokens_per_request:
            return False
        
        return True
    
    def get_analysis_strategy(self, fragment_text: str, dash_positions: List[int]) -> str:
        """
        Возвращает стратегию анализа
        
        Returns:
            'batch' или 'individual'
        """
        if self.should_use_batch_analysis(fragment_text, dash_positions):
            return "batch"
        else:
            return "individual"
    
    def get_context_for_dash(self, fragment_text: str, dash_position: int, context_sentences: int = 2) -> str:
        """
        Получает контекст вокруг конкретного тире для individual анализа
        
        Args:
            fragment_text: Полный текст фрагмента
            dash_position: Позиция тире
            context_sentences: Количество предложений контекста с каждой стороны
            
        Returns:
            Контекстный текст вокруг тире
        """
        # Простое разделение на предложения по знакам препинания
        sentences = self._split_into_sentences(fragment_text)
        
        # Находим предложение с тире
        dash_sentence_idx = self._find_sentence_with_dash(sentences, dash_position)
        
        if dash_sentence_idx == -1:
            return fragment_text  # Fallback на весь текст
        
        # Получаем контекстные предложения
        start_idx = max(0, dash_sentence_idx - context_sentences)
        end_idx = min(len(sentences), dash_sentence_idx + context_sentences + 1)
        
        context_sentences = sentences[start_idx:end_idx]
        return " ".join(context_sentences)
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Простое разделение на предложения"""
        import re
        # Разделяем по знакам окончания предложения
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _find_sentence_with_dash(self, sentences: List[str], dash_position: int) -> int:
        """Находит индекс предложения, содержащего тире"""
        current_pos = 0
        for i, sentence in enumerate(sentences):
            sentence_end = current_pos + len(sentence)
            if current_pos <= dash_position < sentence_end:
                return i
            current_pos = sentence_end + 1  # +1 для пробела между предложениями
        return -1


def create_default_model_configs() -> Dict[str, ModelConfig]:
    """Создает конфигурации для разных типов моделей"""
    return {
        "small": ModelConfig(
            context_size=4000,
            max_tokens_per_request=500,
            batch_threshold_dashes=2,
            batch_threshold_context_ratio=0.2
        ),
        "medium": ModelConfig(
            context_size=8000,
            max_tokens_per_request=1000,
            batch_threshold_dashes=3,
            batch_threshold_context_ratio=0.3
        ),
        "large": ModelConfig(
            context_size=32000,
            max_tokens_per_request=2000,
            batch_threshold_dashes=5,
            batch_threshold_context_ratio=0.4
        )
    }

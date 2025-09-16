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
    
    # Методы для работы с контекстом удалены, так как теперь используется полный текст фрагмента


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

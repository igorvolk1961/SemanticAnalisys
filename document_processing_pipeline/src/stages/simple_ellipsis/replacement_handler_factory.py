import sys
from pathlib import Path
from typing import List, Dict, Optional

# Добавляем путь к модулю src
sys.path.append(str(Path(__file__).parent.parent.parent))

from .base_replacement_handler import BaseReplacementHandler
from .sentence_start_dash_handler import SentenceStartDashHandler
from .dialogue_dash_handler import DialogueDashHandler
from .math_dash_handler import MathDashHandler
#from .compound_word_dash_handler import CompoundWordDashHandler
from .sequence_dash_handler import SequenceDashHandler
from .equivalence_replacement_handler import EquivalenceReplacementHandler
from .verb_replacement_handler import VerbReplacementHandler
from .adjective_replacement_handler import AdjectiveReplacementHandler
from .numerical_replacement_handler import NumericalReplacementHandler
from src.utils.morphology_utils import MorphologyHelper


class ReplacementHandlerFactory:
    """Фабрика для создания обработчиков замен тире"""
    
    def __init__(self):
        self.morphology_helper = MorphologyHelper()
        self._handlers = [
            SentenceStartDashHandler(self.morphology_helper),
            MathDashHandler(self.morphology_helper),
#            CompoundWordDashHandler(self.morphology_helper),
            SequenceDashHandler(self.morphology_helper),
            EquivalenceReplacementHandler(self.morphology_helper),
            VerbReplacementHandler(self.morphology_helper),
            AdjectiveReplacementHandler(self.morphology_helper),
            NumericalReplacementHandler(self.morphology_helper),
            DialogueDashHandler(self.morphology_helper)
        ]
    
    def get_handlers(self) -> List[BaseReplacementHandler]:
        """Возвращает список всех обработчиков"""
        return self._handlers
    
    def process_dash(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Optional[Dict]:
        """
        Обрабатывает тире с помощью подходящего обработчика
        
        Args:
            tokens: Список всех токенов
            dash_token_idx: Индекс токена с тире
            sentences: Список предложений
            
        Returns:
            Dict: Результат обработки или None
        """
        for handler in self._handlers:
            result = handler.analyze(tokens, dash_token_idx, sentences)
            if result:
                return result
        return None

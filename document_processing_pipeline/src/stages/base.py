"""
Базовый класс для этапов обработки
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
from loguru import logger
import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import DocumentState, ProcessingStage


class BaseStage(ABC):
    """Базовый класс для всех этапов обработки"""
    
    def __init__(self, stage_name: str):
        self.stage_name = stage_name
        self._enabled = True
    
    @abstractmethod
    async def process(self, state: DocumentState) -> DocumentState:
        """Обработка состояния документа"""
        pass
    
    def is_enabled(self) -> bool:
        """Проверка, включен ли этап"""
        return self._enabled
    
    def set_enabled(self, enabled: bool):
        """Установка статуса включения этапа"""
        self._enabled = enabled
        logger.info(f"Этап {self.stage_name} {'включен' if enabled else 'отключен'}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Получение статистики этапа"""
        return {
            "name": self.stage_name,
            "enabled": self._enabled
        }
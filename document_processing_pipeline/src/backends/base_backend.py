"""
Базовый класс для LLM бэкендов
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from loguru import logger
import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import BackendConfig


class BaseBackend(ABC):
    """Базовый класс для всех LLM бэкендов"""
    
    def __init__(self, config: BackendConfig):
        self.config = config
        self._initialized = False
        self._init_backend()
    
    @abstractmethod
    def _init_backend(self):
        """Инициализация бэкенда"""
        pass
    
    @abstractmethod
    async def generate(self, prompts: List[str]) -> List[Dict[str, Any]]:
        """Генерация ответов для списка промптов"""
        pass
    
    @abstractmethod
    async def generate_single(self, prompt: str) -> Dict[str, Any]:
        """Генерация ответа для одного промпта"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Проверка доступности бэкенда"""
        pass
    
    def get_config(self) -> BackendConfig:
        """Получение конфигурации бэкенда"""
        return self.config
    
    def get_stats(self) -> Dict[str, Any]:
        """Получение статистики бэкенда"""
        return {
            "type": self.config.type,
            "available": self.is_available(),
            "initialized": self._initialized
        }

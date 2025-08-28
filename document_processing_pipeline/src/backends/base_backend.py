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
    _instances = {}  # Словарь для хранения экземпляров синглтонов
    
    def __new__(cls, config: BackendConfig):
        # Создаем ключ на основе типа бэкенда и конфигурации
        config_key = f"{cls.__name__}_{hash(str(config.dict()))}"

        if config_key not in cls._instances:
            instance = super(BaseBackend, cls).__new__(cls)
            cls._instances[config_key] = instance
            logger.info(f"✅ Создан новый экземпляр {cls.__name__} (синглтон)")
        else:
            logger.info(f"♻️ Используется существующий экземпляр {cls.__name__} (синглтон)")

        return cls._instances[config_key]
    
    def __init__(self, config: BackendConfig):
        # Проверяем, не инициализирован ли уже этот экземпляр
        if hasattr(self, '_initialized') and self._initialized:
            logger.info(f"♻️ Экземпляр {self.__class__.__name__} уже инициализирован, пропускаем повторную инициализацию")
            # Убеждаемся, что config обновлен
            self.config = config
            return

        logger.info(f"🚀 Начинаем инициализацию {self.__class__.__name__}")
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

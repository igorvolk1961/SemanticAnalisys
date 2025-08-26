"""
Базовый класс для бэкендов
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from loguru import logger

from ..models import BackendConfig


class BaseBackend(ABC):
    """Базовый класс для всех бэкендов"""
    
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


class BackendManager:
    """Менеджер бэкендов"""
    
    def __init__(self):
        self.backends = {}
        self._current_backend = None
    
    def register_backend(self, backend_type: str, backend: BaseBackend):
        """Регистрация бэкенда"""
        self.backends[backend_type] = backend
        logger.info(f"Бэкенд {backend_type} зарегистрирован")
    
    def get_backend(self, backend_type: str) -> Optional[BaseBackend]:
        """Получение бэкенда по типу"""
        return self.backends.get(backend_type)
    
    def set_current_backend(self, backend_type: str):
        """Установка текущего бэкенда"""
        if backend_type in self.backends:
            self._current_backend = backend_type
            logger.info(f"Текущий бэкенд установлен: {backend_type}")
        else:
            logger.error(f"Бэкенд {backend_type} не найден")
    
    def get_current_backend(self) -> Optional[BaseBackend]:
        """Получение текущего бэкенда"""
        if self._current_backend:
            return self.backends.get(self._current_backend)
        return None
    
    def get_available_backends(self) -> List[str]:
        """Получение списка доступных бэкендов"""
        return [
            backend_type for backend_type, backend in self.backends.items()
            if backend.is_available()
        ]
    
    def get_stats(self) -> Dict[str, Any]:
        """Получение статистики всех бэкендов"""
        stats = {
            "current_backend": self._current_backend,
            "available_backends": self.get_available_backends(),
            "backends": {}
        }
        
        for backend_type, backend in self.backends.items():
            stats["backends"][backend_type] = backend.get_stats()
        
        return stats 
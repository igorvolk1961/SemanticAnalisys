"""
Менеджер бэкендов для Document Processing Pipeline
"""

from typing import Dict, List, Optional, Any
from loguru import logger
import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from .base_backend import BaseBackend
from models import BackendConfig, BackendType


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


def create_backend(backend_config: BackendConfig) -> BaseBackend:
    """Создание бэкенда по конфигурации"""
    if backend_config.type == BackendType.VLLM:
        from .openai_vllm_backend import OpenAIvLLMBackend
        backend = OpenAIvLLMBackend(backend_config)
        return backend
    elif backend_config.type == BackendType.OLLAMA:
        from .ollama import OllamaBackend
        return OllamaBackend(backend_config)
    elif backend_config.type == BackendType.LLAMACPP:
        # TODO: Реализовать LlamaCPP бэкенд
        logger.warning("LlamaCPP бэкенд не реализован, используется Ollama")
        from .ollama import OllamaBackend
        return OllamaBackend(backend_config)
    else:
        raise ValueError(f"Неподдерживаемый тип бэкенда: {backend_config.type}") 

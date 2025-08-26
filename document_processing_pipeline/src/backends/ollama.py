"""
Ollama бэкенд (заглушка)
"""

import aiohttp
from typing import List, Dict, Any
from loguru import logger

from .base import BaseBackend
from ..models import BackendConfig


class OllamaBackend(BaseBackend):
    """Ollama бэкенд"""
    
    def __init__(self, config: BackendConfig):
        super().__init__(config)
    
    def _init_backend(self):
        """Инициализация Ollama бэкенда"""
        logger.info("Инициализация Ollama бэкенда...")
        # TODO: Реализовать подключение к Ollama
        self._initialized = True
        logger.info("Ollama бэкенд инициализирован")
    
    async def generate(self, prompts: List[str]) -> List[Dict[str, Any]]:
        """Генерация ответов для списка промптов"""
        logger.info(f"Генерация ответов для {len(prompts)} промптов через Ollama")
        
        results = []
        for prompt in prompts:
            result = await self.generate_single(prompt)
            results.append(result)
        
        return results
    
    async def generate_single(self, prompt: str) -> Dict[str, Any]:
        """Генерация ответа для одного промпта"""
        logger.info("Генерация ответа через Ollama (заглушка)")
        
        # TODO: Реализовать реальное обращение к Ollama API
        return {
            "success": True,
            "content": f"Ollama ответ на: {prompt[:50]}...",
            "model": self.config.model,
            "backend": "ollama"
        }
    
    def is_available(self) -> bool:
        """Проверка доступности Ollama бэкенда"""
        # TODO: Реализовать проверку доступности Ollama
        return self._initialized 
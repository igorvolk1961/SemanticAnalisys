"""
OpenAI vLLM бэкенд для Document Processing Pipeline
"""

import json
import uuid
import asyncio
import aiohttp
from typing import List, Dict, Any, Optional
from loguru import logger
import sys
from pathlib import Path
from time import perf_counter

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from .base_backend import BaseBackend
from models import BackendConfig

# Импортируем SSH-туннель
try:
    from utils.ssh_tunnel import SSHTunnel
    SSH_TUNNEL_AVAILABLE = True
except ImportError as e:
    SSH_TUNNEL_AVAILABLE = False
    logger.warning(f"SSH-туннель недоступен: {e}")


class OpenAIvLLMBackend(BaseBackend):
    """OpenAI vLLM бэкенд"""
    
    def __init__(self, config: BackendConfig):
        super().__init__(config)
        
        # Инициализируем атрибуты только если они еще не существуют
        if not hasattr(self, 'session'):
            self.session = None
        if not hasattr(self, 'async_session'):
            self.async_session = None
        if not hasattr(self, 'request_metrics'):
            self.request_metrics = {}
        if not hasattr(self, 'batch_counter'):
            self.batch_counter = 0
        if not hasattr(self, 'tunnel'):
            self.tunnel = None
    
    def _init_backend(self):
        """Инициализация OpenAI vLLM бэкенда"""
        logger.info("Инициализация OpenAI vLLM бэкенда...")
        
        # Извлекаем параметры из конфигурации
        self.base_url = getattr(self.config, 'base_url', 'http://localhost:8000/v1')
        self.api_key = getattr(self.config, 'api_key', 'EMPTY')
        self.model_name = getattr(self.config, 'model', 'llama-2-7b')
        self.timeout = getattr(self.config, 'timeout', 300)
        self.max_retries = getattr(self.config, 'max_retries', 3)
        
        # SSH tunnel parameters
        self.remote_host = getattr(self.config, 'remote_host', None)
        self.remote_port = getattr(self.config, 'remote_port', 22)
        self.ssh_user = getattr(self.config, 'ssh_user', None)
        self.ssh_password = getattr(self.config, 'ssh_password', None)
        self.vllm_port = getattr(self.config, 'vllm_port', 8000)
        self.timeouts = {
            "pre_password_delay": getattr(self.config, 'pre_password_delay', 4),
            "post_password_delay": getattr(self.config, 'post_password_delay', 10),
            "connection_timeout": getattr(self.config, 'connection_timeout', 5),
            "retry_delay": getattr(self.config, 'retry_delay', 3),
            "max_attempts": getattr(self.config, 'max_attempts', 5)
        }
        
        # Инициализируем параметры SSH туннеля, но не создаем его сразу (ленивая инициализация)
        if self.remote_host and SSH_TUNNEL_AVAILABLE:
            logger.info("SSH-туннель будет создан при первом запросе (ленивая инициализация)")
            # Устанавливаем URL для локального подключения
            self.base_url = f"http://localhost:{self.vllm_port}/v1"
        elif self.remote_host and not SSH_TUNNEL_AVAILABLE:
            logger.error("❌ SSH-туннель недоступен, но указан remote_host")
            raise RuntimeError("SSH-туннель недоступен")
        
        # Параметры генерации
        self.temperature = getattr(self.config, 'temperature', 0.1)
        self.top_p = getattr(self.config, 'top_p', 0.9)
        self.top_k = getattr(self.config, 'top_k', 10)
        self.presence_penalty = getattr(self.config, 'presence_penalty', 0.1)
        self.max_tokens = getattr(self.config, 'max_tokens', 3700)
        
        self._initialized = True
        logger.info("OpenAI vLLM бэкенд инициализирован")
    
    def _ensure_ssh_tunnel(self):
        """Ленивое создание SSH туннеля при необходимости"""
        if not self.remote_host or not SSH_TUNNEL_AVAILABLE:
            return
        
        # Проверяем, не создан ли уже SSH-туннель
        if hasattr(self, 'tunnel') and self.tunnel is not None:
            # Проверяем, что туннель активен
            if hasattr(self.tunnel, 'pty') and self.tunnel.pty is not None:
                try:
                    is_alive = self.tunnel.pty.isalive()
                    if is_alive:
                        logger.info("♻️ SSH-туннель активен, используем существующий")
                        return
                    else:
                        logger.warning("⚠️ SSH-туннель неактивен, пересоздаем")
                except Exception as e:
                    logger.warning(f"⚠️ Ошибка проверки SSH-туннеля: {e}, пересоздаем")
            else:
                logger.warning("⚠️ SSH-туннель не имеет pty, пересоздаем")
        
        logger.info("Создание SSH-туннеля при первом запросе...")
        
        try:
            self.tunnel = SSHTunnel(
                ssh_host=self.remote_host,
                ssh_port=self.remote_port,
                ssh_user=self.ssh_user,
                ssh_password=self.ssh_password,
                vllm_port=self.vllm_port,
                timeouts=self.timeouts
            )
            
            self.tunnel.start()
            logger.info(f"✅ SSH-туннель создан. URL: {self.base_url}")
            
        except Exception as e:
            logger.error(f"❌ Ошибка создания SSH-туннеля: {e}")
            import traceback
            logger.error(f"Трассировка: {traceback.format_exc()}")
            raise
    
    async def _ensure_session(self):
        """Обеспечение инициализации async сессии"""
        if self.async_session is None:
            self.async_session = aiohttp.ClientSession()
    
    async def _send_request(self, message: str, request_id: str) -> Dict:
        """Отправка запроса к vLLM через OpenAI-compatible API"""
        await self._ensure_session()
        
        # Ленивое создание SSH туннеля при необходимости
        self._ensure_ssh_tunnel()
        
        # Проверяем состояние SSH-туннеля перед запросом
        if self.tunnel:
            if hasattr(self.tunnel, 'pty') and self.tunnel.pty:
                try:
                    is_alive = self.tunnel.pty.isalive()
                    if not is_alive:
                        logger.error("❌ SSH-туннель неактивен перед запросом!")
                        raise RuntimeError("SSH tunnel is not alive")
                except Exception as e:
                    logger.error(f"❌ Ошибка проверки SSH-туннеля: {e}")
                    raise
            else:
                logger.error("❌ SSH-туннель не имеет pty!")
                raise RuntimeError("SSH tunnel pty is not available")
        else:
            logger.error("❌ SSH-туннель не существует!")
            raise RuntimeError("SSH tunnel is not available")
        
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        # Подсчет токенов входа (приблизительно)
        input_text = f"You are a helpful assistant.{message}"
        input_tokens = len(input_text.split())
        
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": message}
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "presence_penalty": self.presence_penalty,
            "max_tokens": self.max_tokens
        }
        
        # Логирование запроса
        logger.info(f"Отправка запроса к vLLM (ID: {request_id})")
        
        metrics = {
            'start_time': perf_counter(),
            'success': False,
            'error': None,
            'prompt': message[:200] + "..." if len(message) > 200 else message,
            'input_tokens': input_tokens
        }
        
        try:
            async with self.async_session.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout
            ) as response:
                if response.status != 200:
                    error_body = await response.text()
                    error = f"HTTP error {response.status}: {error_body}"
                    logger.error(f"❌ HTTP ошибка: {error}")
                    
                    logger.error("Остановка программы для анализа HTTP ошибки")
                    import sys
                    sys.exit(0)
                    
                    metrics.update({
                        'error': error,
                        'latency': perf_counter() - metrics['start_time']
                    })
                    return {
                        "error": error,
                        "success": False
                    }, metrics
                
                result = await response.json()
                logger.info(f"✅ Ответ получен успешно")
                
                # Получение количества выходных токенов
                output_tokens = result.get("usage", {}).get("completion_tokens", 0)
                
                metrics.update({
                    'latency': perf_counter() - metrics['start_time'],
                    'success': True,
                    'output_tokens': output_tokens
                })
                
                # Добавление поля success в результат
                result['success'] = True
                return result, metrics
                
        except Exception as e:
            error = str(e)
            logger.error(f"❌ Исключение при отправке запроса: {e}")
            logger.error(f"Тип исключения: {type(e).__name__}")
            import traceback
            logger.error(f"Трассировка: {traceback.format_exc()}")
            
            logger.error("Остановка программы для анализа ошибки")
            import sys
            sys.exit(0)
            
            metrics.update({
                'error': error,
                'latency': perf_counter() - metrics['start_time']
            })
            return {
                "error": error,
                "success": False
            }, metrics
        finally:
            self.request_metrics[request_id] = metrics
    
    async def generate(self, prompts: List[str]) -> List[Dict[str, Any]]:
        """Пакетная обработка запросов"""
        batch_id = f"batch_{self.batch_counter:04d}"
        self.batch_counter += 1
        
        logger.info(f"Начало обработки {batch_id} с {len(prompts)} промптами")
        
        # Создание задач
        tasks = [
            self._send_request(prompt, f"{batch_id}_{i:04d}")
            for i, prompt in enumerate(prompts)
        ]
        
        # Выполнение
        results = await asyncio.gather(*tasks)
        responses, metrics = zip(*results)
        
        # Логирование результатов
        self._log_batch_metrics(batch_id, metrics)
        
        return list(responses)
    
    async def generate_single(self, prompt: str) -> Dict[str, Any]:
        """Генерация ответа для одного промпта"""
        logger.info("Генерация ответа через OpenAI vLLM")
        
        request_id = f"single_{uuid.uuid4().hex[:8]}"
        result, metrics = await self._send_request(prompt, request_id)
        
        if result.get('success'):
            # Извлекаем контент из ответа
            content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            return {
                "success": True,
                "content": content,
                "model": self.model_name,
                "backend": "openai_vllm",
                "metrics": metrics
            }
        else:
            return {
                "success": False,
                "error": result.get("error", "Unknown error"),
                "backend": "openai_vllm"
            }
    
    def _log_batch_metrics(self, batch_id: str, metrics: List[Dict]):
        """Логирование метрик пакетной обработки"""
        success_count = sum(1 for m in metrics if m.get('success', False))
        total_count = len(metrics)
        success_rate = success_count / total_count if total_count > 0 else 0
        
        latencies = [m.get('latency', 0) for m in metrics if m.get('success', False)]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        
        logger.info(f"Пакет {batch_id}: {success_count}/{total_count} успешных ({success_rate:.2%}), средняя задержка: {avg_latency:.2f}с")
        
        if success_count < total_count:
            errors = {}
            for m in metrics:
                if not m.get('success', False):
                    error = m.get('error', 'Неизвестная ошибка')
                    errors[error] = errors.get(error, 0) + 1
            
            for error, count in errors.items():
                logger.warning(f"  - {error}: {count} раз")
    
    def is_available(self) -> bool:
        """Проверка доступности OpenAI vLLM бэкенда"""
        return self._initialized
    
    async def close(self):
        """Закрытие всех сессий"""
        if self.session:
            self.session.close()
            self.session = None
        if self.async_session:
            await self.async_session.close()
            self.async_session = None
    
    def __del__(self):
        """Деструктор для закрытия SSH-туннеля"""
        if hasattr(self, 'tunnel') and self.tunnel is not None:
            try:
                self.tunnel.stop()
            except Exception:
                pass  # Игнорируем ошибки при удалении объекта
    
    def stop_tunnel(self):
        """Остановка SSH-туннеля"""
        if self.tunnel:
            try:
                logger.info("Остановка SSH-туннеля...")
                self.tunnel.stop()
                logger.info("SSH-туннель остановлен")
            except Exception as e:
                logger.error(f"Ошибка остановки SSH-туннеля: {e}")

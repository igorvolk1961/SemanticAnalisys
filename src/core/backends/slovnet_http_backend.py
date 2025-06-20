"""
HTTP бэкенд для Slovnet
Обращается к удаленному серверу Slovnet
"""

import json
import logging
import requests
import asyncio
from typing import Dict, List, Any
from loguru import logger

from core.backends.base_backend import BaseBackend
from core.config.model_config import ModelConfig, SlovnetHttpConfig
from utils.ssh_tunnel import SSHTunnel

class SlovnetHttpBackend(BaseBackend):
    """HTTP бэкенд для работы с удаленным сервером Slovnet"""
    
    @classmethod
    def from_config(cls, model_config: ModelConfig) -> 'SlovnetHttpBackend':
        """Create backend instance from config"""
        return cls(model_config)

    def __init__(self, model_config: ModelConfig):
        super().__init__(logging_config={}, model_config=model_config.dict())
        if not model_config.slovnet_http:
            raise ValueError("SlovnetHttp config not found in model config")
        
        self.http_config: SlovnetHttpConfig = model_config.slovnet_http
        self.tunnel = None

        if self.http_config.remote_host:
            timeouts = {
                "pre_password_delay": self.http_config.pre_password_delay,
                "post_password_delay": self.http_config.post_password_delay,
                "connection_timeout": self.http_config.connection_timeout,
                "retry_delay": self.http_config.retry_delay,
                "max_attempts": self.http_config.max_attempts
            }
            local_port = self.http_config.local_port or 8081

            try:
                parsed_url = requests.utils.urlparse(self.http_config.server_url)
                remote_port = self.http_config.slovnet_port or parsed_url.port or 80
            except Exception as e:
                logger.error(f"Could not parse server_url to get remote port: {e}. Defaulting to 8080.")
                remote_port = 8080

            self.tunnel = SSHTunnel(
                ssh_host=self.http_config.remote_host,
                ssh_port=self.http_config.remote_port or 22,
                ssh_user=self.http_config.ssh_user,
                ssh_password=self.http_config.ssh_password,
                remote_port=remote_port,
                local_port=local_port,
                timeouts=timeouts
            )
            self.tunnel.start()
            self.http_config.server_url = f"http://localhost:{local_port}"

        self._check_server_health()
        logger.info(f"Slovnet HTTP backend initialized. Server: {self.http_config.server_url}, SSH Tunnel: {'Active' if self.tunnel else 'Inactive'}")
    
    def __del__(self):
        if self.tunnel:
            self.tunnel.stop()
    
    def _check_server_health(self):
        """Проверяет доступность сервера"""
        try:
            health_url = self.http_config.server_url.rstrip('/') + "/health"
            response = requests.get(
                health_url,
                timeout=self.http_config.timeout
            )
            response.raise_for_status()
            
            health_data = response.json()
            if health_data.get('status') == 'healthy':
                logger.info("Slovnet server is healthy")
            else:
                logger.warning("Slovnet server health check failed")
                
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to connect to Slovnet server: {e}")
            raise ConnectionError(f"Cannot connect to Slovnet server at {self.http_config.server_url}")
    
    async def run_request(self, text: str, **kwargs) -> str:
        """
        Анализирует текст через HTTP API
        
        Args:
            text: Текст для анализа
            
        Returns:
            Результат синтаксического анализа в JSON формате
        """
        if not text.strip():
            return json.dumps({"text": text, "sentences": []}, ensure_ascii=False)
        
        logger.debug(f"Slovnet HTTP received text (type: {type(text)}): '{text[:500]}...'")
        
        payload = {"text": text}
        
        for attempt in range(self.http_config.max_retries + 1):
            try:
                post_url = self.http_config.server_url.rstrip('/') + "/"
                response = await asyncio.to_thread(
                    requests.post,
                    post_url,
                    json=payload,
                    timeout=self.http_config.timeout,
                    headers={'Content-Type': 'application/json'}
                )
                response.raise_for_status()
                
                result = response.json()
                logger.debug(f"Successfully analyzed text (length: {len(text)})")
                
                return json.dumps(result, indent=2, ensure_ascii=False)
                
            except requests.exceptions.Timeout as e:
                logger.warning(f"Request timeout (attempt {attempt + 1}/{self.http_config.max_retries + 1})")
                if attempt == self.http_config.max_retries:
                    raise TimeoutError("Slovnet server request timeout") from e
                    
            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed (attempt {attempt + 1}/{self.http_config.max_retries + 1}): {e}")
                if attempt == self.http_config.max_retries:
                    raise ConnectionError(f"Failed to communicate with Slovnet server: {e}") from e
        return "" # Should not be reached

    def get_model_name(self) -> str:
        return self.model_config.name

    def stop(self):
        """Stop the SSH tunnel"""
        if self.tunnel:
            self.tunnel.stop()

    async def generate(self, prompts: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Generates responses for a batch of prompts by running syntax analysis via HTTP.
        This method acts as an adapter for the BatchProcessor.
        """
        tasks = [self.run_request(text, **kwargs) for text in prompts]
        results_json = await asyncio.gather(*tasks, return_exceptions=True)
        
        results = []
        for res in results_json:
            if isinstance(res, Exception):
                logger.error(f"Slovnet HTTP request failed: {res}")
                results.append({"error": str(res), "success": False})
            else:
                results.append({
                    "choices": [{"message": {"content": res}}],
                    "success": True
                })
        return results 
import asyncio
import requests
import importlib.util
import sys
from pathlib import Path
from typing import Dict, Any
from .base_backend import BaseBackend
from loguru import logger

# Динамический импорт SSHTunnel
def get_ssh_tunnel():
    # Находим путь к ssh_tunnel.py
    project_root = Path(__file__).parent.parent.parent.parent
    ssh_tunnel_path = project_root / "src" / "utils" / "ssh_tunnel.py"
    
    if not ssh_tunnel_path.exists():
        raise ImportError(f"SSH tunnel module not found at {ssh_tunnel_path}")
    
    # Загружаем модуль
    spec = importlib.util.spec_from_file_location("ssh_tunnel", ssh_tunnel_path)
    ssh_tunnel_module = importlib.util.module_from_spec(spec)
    sys.modules["ssh_tunnel"] = ssh_tunnel_module
    spec.loader.exec_module(ssh_tunnel_module)
    
    return ssh_tunnel_module.SSHTunnel

SSHTunnel = get_ssh_tunnel()

class SlovnetBackend(BaseBackend):
    """HTTP бэкенд для работы с удаленным сервером Slovnet через SSH-туннель"""
    
    def __init__(self, logging_config: dict, model_config: dict):
        super().__init__(logging_config, model_config)
        self.server_url = model_config.get('server_url', 'http://localhost:8001')
        self.timeout = model_config.get('timeout', 60)
        self.max_retries = model_config.get('max_retries', 3)
        self.request_metrics = {}
        
        # SSH tunnel setup
        self.tunnel = None
        if model_config.get('remote_host'):
            timeouts = {
                "pre_password_delay": model_config.get('pre_password_delay', 4),
                "post_password_delay": model_config.get('post_password_delay', 10),
                "connection_timeout": model_config.get('connection_timeout', 5),
                "retry_delay": model_config.get('retry_delay', 3),
                "max_attempts": model_config.get('max_attempts', 5)
            }
            
            self.tunnel = SSHTunnel(
                ssh_host=model_config['remote_host'],
                ssh_port=model_config.get('remote_port', 22),
                ssh_user=model_config['ssh_user'],
                ssh_password=model_config['ssh_password'],
                remote_port=model_config.get('slovnet_port', 8001),
                local_port=model_config.get('local_port', 8001),
                timeouts=timeouts
            )
            self.tunnel.start()
            self.server_url = f"http://localhost:{self.tunnel.local_port}"
            logger.info(f"SSH tunnel established. Server URL: {self.server_url}")

    def __del__(self):
        if self.tunnel:
            try:
                self.tunnel.stop()
            except Exception as e:
                logger.error(f"Error stopping SSH tunnel: {e}")

    async def run_request(self, text: str, **kwargs) -> str:
        """Отправляет запрос к HTTP серверу Slovnet через SSH-туннель"""
        payload = {"text": text}
        
        for attempt in range(self.max_retries + 1):
            try:
                # Отправляем запрос на корневой путь
                response = await asyncio.to_thread(
                    requests.post,
                    self.server_url,
                    json=payload,
                    timeout=self.timeout,
                    headers={'Content-Type': 'application/json'}
                )
                response.raise_for_status()
                
                # Парсим JSON ответ и конвертируем в CoNLL-U формат
                result = response.json()
                return self._convert_to_conllu(result)
                
            except requests.exceptions.Timeout as e:
                logger.warning(f"Request timeout (attempt {attempt + 1}/{self.max_retries + 1})")
                if attempt == self.max_retries:
                    raise TimeoutError("Slovnet server request timeout") from e
                    
            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed (attempt {attempt + 1}/{self.max_retries + 1}): {e}")
                if attempt == self.max_retries:
                    raise ConnectionError(f"Failed to communicate with Slovnet server: {e}") from e
        return "" # Should not be reached

    def _convert_to_conllu(self, result: dict) -> str:
        """Конвертирует JSON ответ сервера в CoNLL-U формат"""
        conllu_lines = []
        
        for sentence in result.get('sentences', []):
            for token in sentence.get('tokens', []):
                # Формат CoNLL-U: ID, FORM, LEMMA, UPOS, XPOS, FEATS, HEAD, DEPREL, DEPS, MISC
                conllu_line = f"{token.get('id', '1')}\t{token.get('text', '_')}\t{token.get('lemma', '_')}\t{token.get('pos', '_')}\t{token.get('pos', '_')}\t{token.get('feats', '_')}\t{token.get('head_id', '0')}\t{token.get('deprel', '_')}\t_\t_"
                conllu_lines.append(conllu_line)
            conllu_lines.append("")  # Пустая строка между предложениями
        
        return "\n".join(conllu_lines)

    async def generate(self, prompts: list[str], **kwargs) -> list[dict]:
        """Адаптер для совместимости с BatchProcessor"""
        results = []
        for prompt in prompts:
            try:
                conllu_result = await self.run_request(prompt)
                results.append({
                    "text": prompt,
                    "conllu": conllu_result,
                    "success": True
                })
            except Exception as e:
                results.append({
                    "text": prompt,
                    "error": str(e),
                    "success": False
                })
        return results
    

    @classmethod
    def from_config(cls, logging_config: Dict[str, Any], model_config: Dict[str, Any]) -> 'SlovnetBackend':
        """Create backend instance from config"""
        return cls(logging_config=logging_config, model_config=model_config)            

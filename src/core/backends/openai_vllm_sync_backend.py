# core/backends/openai_vllm_sync_backend.py
import json
import uuid
import os
import logging
import requests
from datetime import datetime
from time import perf_counter
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
import psutil
from loguru import logger
from winpty import PtyProcess
import subprocess
import time

from .openai_vllm_common import BaseOpenAIvLLMBackend, SystemMetrics, SSHTunnel



class OpenAIvLLMSyncBackend(BaseOpenAIvLLMBackend):
    def __init__(self,
                 logging_config: Dict[str, Any],
                 base_url: str = None,  # Will be constructed from host and port
                 api_key: str = "EMPTY",
                 model_name: str = "gpt-3.5-turbo",
                 temperature: float = 0.7,
                 top_p: float = 0.9,
                 max_tokens: int = 1024,
                 timeout: int = 300,
                 remote_host: Optional[str] = None,
                 remote_port: Optional[int] = None,
                 ssh_user: Optional[str] = None,
                 ssh_password: Optional[str] = None,
                 vllm_port: Optional[int] = 8000,
                 pre_password_delay: int = 4,
                 post_password_delay: int = 10,
                 connection_timeout: int = 5,
                 retry_delay: int = 3,
                 max_attempts: int = 5):
        
        super().__init__(
            logging_config=logging_config,
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            timeout=timeout,
            remote_host=remote_host,
            remote_port=remote_port,
            ssh_user=ssh_user,
            ssh_password=ssh_password,
            vllm_port=vllm_port,
            pre_password_delay=pre_password_delay,
            post_password_delay=post_password_delay,
            connection_timeout=connection_timeout,
            retry_delay=retry_delay,
            max_attempts=max_attempts
        )
        
        self.generation_params = {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "n": 1
        }

        # Инициализация метрик
        self.request_metrics = defaultdict(dict)
        self.system_metrics = []
        self.batch_counter = 0
        self.num_request = 0

    def _get_system_metrics(self) -> SystemMetrics:
        """Сбор системных метрик"""
        return SystemMetrics(
            cpu_usage=psutil.cpu_percent(),
            ram_usage=psutil.virtual_memory().percent
        )

    def _ensure_session(self):
        """Синхронная инициализация сессии"""
        if self.session is None:
            self.session = requests.Session()

    def _send_request(self, message: str, request_id: str) -> Dict:
        """Отправка запроса к vLLM через OpenAI-compatible API"""
        # Ensure session is initialized
        self._ensure_session()
        
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": message}
            ],
            **self.generation_params
        }

        metrics = {
            'request_id': request_id,
            'start_time': perf_counter(),
            'success': False,
            'error': None,
            'prompt': message[:200] + "..." if len(message) > 200 else message
        }

        try:
            # Сбор системных метрик
            metrics['system_metrics'] = self._get_system_metrics()
            
            response = self.session.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout
            )
            
            logger.info(f"Response number: {self.num_request}")
            self.num_request += 1
            if self.num_request % 100 == 0:
                logger.info(f"Number of requests: {self.num_request}")
            
            if response.status_code != 200:
                error = f"HTTP error {response.status_code}: {response.text}"
                logger.error(f"Request failed: {error}")
                logger.error(f"Request payload: {json.dumps(payload, indent=2)}")
                metrics.update({
                    'error': error,
                    'latency': perf_counter() - metrics['start_time']
                })
                return {"error": error}, metrics

            result = response.json()
            metrics.update({
                'latency': perf_counter() - metrics['start_time'],
                'success': True,
                'output_tokens': result.get("usage", {}).get("completion_tokens", 0)
            })
            
            # Парсинг JSON ответа
            try:
                content = result["choices"][0]["message"]["content"]
                json_str = content[content.find('{'):]
                parsed = json.loads(json_str.strip())
                return parsed, metrics
            except (json.JSONDecodeError, KeyError, IndexError) as e:
                error = f"JSON parse error: {str(e)}"
                metrics.update({
                    'error': error,
                    'latency': perf_counter() - metrics['start_time']
                })
                return {"error": error, "raw": content}, metrics

        except Exception as e:
            metrics.update({
                'error': str(e),
                'latency': perf_counter() - metrics['start_time']
            })
            logger.error(f"Request {request_id} failed: {str(e)}")
            return {"error": str(e)}, metrics
        finally:
            self.request_metrics[request_id] = metrics

    def generate(self, prompts: List[str]) -> List[Dict]:
        """Пакетная обработка запросов"""
        
        batch_id = f"batch_{self.batch_counter:04d}"
        self.batch_counter += 1
        
        logger.info(f"Starting {batch_id} with {len(prompts)} prompts")
        
        # Сбор метрик
        start_metrics = self._get_system_metrics()
        self.system_metrics.append(start_metrics)
        
        # Выполнение запросов
        results = []
        metrics = []
        for i, prompt in enumerate(prompts):
            response, request_metrics = self._send_request(prompt, f"{batch_id}_{i:04d}")
            results.append(response)
            metrics.append(request_metrics)
        
        # Логирование результатов
        self._log_batch_metrics(batch_id, metrics)
        
        return results

    def _log_batch_metrics(self, batch_id: str, metrics: List[dict]):
        """Логирование метрик батча"""
        # Фильтруем метрики, где есть latency
        valid_metrics = [m for m in metrics if 'latency' in m]
        
        if not valid_metrics:
            logger.warning(f"No valid latency metrics found for batch {batch_id}")
            report = {
                "batch_id": batch_id,
                "timestamp": datetime.now().isoformat(),
                "total_requests": len(metrics),
                "success_rate": sum(m.get('success', False) for m in metrics) / len(metrics),
                "latency_stats": {
                    "min": None,
                    "max": None,
                    "mean": None,
                    "p95": None
                },
                "token_stats": {
                    "output": sum(m.get('output_tokens', 0) for m in metrics)
                }
            }
        else:
            report = {
                "batch_id": batch_id,
                "timestamp": datetime.now().isoformat(),
                "total_requests": len(metrics),
                "success_rate": sum(m.get('success', False) for m in metrics) / len(metrics),
                "latency_stats": {
                    "min": min(m['latency'] for m in valid_metrics),
                    "max": max(m['latency'] for m in valid_metrics),
                    "mean": np.mean([m['latency'] for m in valid_metrics]),
                    "p95": np.percentile([m['latency'] for m in valid_metrics], 95)
                },
                "token_stats": {
                    "output": sum(m.get('output_tokens', 0) for m in metrics)
                }
            }
        
        logger.info(f"Batch processing metrics: {json.dumps(report, indent=2)}")

    def _setup_openai_logging(self, config: Dict[str, Any]):
        """Настройка логирования для OpenAI API"""
        log_level = config.get('level', 'INFO')
        
        # Настройка логгера HTTP-клиента
        class HTTPLogFilter(logging.Filter):
            def filter(self, record):
                return "requests" in record.name

        class HTTPLogHandler(logging.Handler):
            def emit(self, record):
                try:
                    msg = self.format(record)
                    logger.log(record.levelname, f"[OpenAI API] {msg}")
                except Exception:
                    self.handleError(record)

        # Настройка логгера requests
        requests_logger = logging.getLogger("requests")
        requests_logger.setLevel(log_level)
        requests_logger.addHandler(HTTPLogHandler())
        requests_logger.addFilter(HTTPLogFilter())
        requests_logger.propagate = False

    def close(self):
        """Закрытие соединений"""
        if self.session:
            self.session.close()
            self.session = None
        if self.tunnel:
            self.tunnel.stop()
            self.tunnel = None

    def save_metrics(self, output_dir: str):
        """Сохранение всех метрик"""
        metrics_file = os.path.join(output_dir, "full_metrics.json")
        with open(metrics_file, 'w') as f:
            json.dump({
                "requests": self.request_metrics,
                "system_metrics": [vars(m) for m in self.system_metrics]
            }, f, indent=2)
        
        logger.info(f"Saved full metrics to {metrics_file}")
        return metrics_file 
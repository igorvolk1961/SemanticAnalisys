# core/backends/llamacpp_backend.py
import json
import uuid
import asyncio
import aiohttp
import os
import logging
from datetime import datetime
from time import perf_counter
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
import psutil
from loguru import logger

@dataclass
class SystemMetrics:
    cpu_usage: float
    ram_usage: float

class LlamaCppBackend:
    def __init__(self,
                 logging_config: Dict[str, Any],
                 base_url: str = "http://localhost:8080",
                 model_name: str = "gigachat-20b-a3b-instruct-q4_0.gguf",
                 temperature: float = 0.7,
                 top_p: float = 0.9,
                 max_tokens: int = 1024,
                 n_ctx: int = 2048,
                 timeout: int = 300):
        
        self.base_url = base_url
        self.model_name = model_name
        self.timeout = timeout
        self.session = aiohttp.ClientSession()
        
        # Настройка логирования
        self._setup_llamacpp_logging(logging_config)
        
        self.generation_params = {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "n_ctx": n_ctx,
            "stream": False
        }

        # Инициализация метрик
        self.request_metrics = defaultdict(dict)
        self.system_metrics = []
        self.batch_counter = 0

    def _setup_llamacpp_logging(self, config: Dict[str, Any]):
        """Настройка логирования для llama.cpp"""
        log_level = config.get('level', 'INFO')
        
        # Настройка логгера HTTP-клиента
        class HTTPLogFilter(logging.Filter):
            def filter(self, record):
                return "aiohttp.client" in record.name

        class HTTPLogHandler(logging.Handler):
            def emit(self, record):
                try:
                    msg = self.format(record)
                    logger.log(record.levelname, f"[llama.cpp HTTP] {msg}")
                except Exception:
                    self.handleError(record)

        # Настройка логгера aiohttp
        aiohttp_logger = logging.getLogger("aiohttp.client")
        aiohttp_logger.setLevel(log_level)
        aiohttp_logger.addHandler(HTTPLogHandler())
        aiohttp_logger.addFilter(HTTPLogFilter())
        aiohttp_logger.propagate = False

    async def _get_system_metrics(self) -> SystemMetrics:
        """Сбор системных метрик"""
        return SystemMetrics(
            cpu_usage=psutil.cpu_percent(),
            ram_usage=psutil.virtual_memory().percent
        )

    async def _send_request(self, session: aiohttp.ClientSession, message: str, request_id: str) -> Dict:
        """Отправка запроса к серверу llama.cpp"""
        url = f"{self.base_url}/completion"
        headers = {"Content-Type": "application/json"}
        chat_template = "<s>You are a helpful assistant<|message_sep|>user<|role_sep|>{message}<|message_sep|>assistant<|role_sep|>"
        prompt = chat_template.replace("{message}", message)
        
        payload = {
            "prompt": prompt,
            **self.generation_params
        }

        metrics = {
            'request_id': request_id,
            'start_time': perf_counter(),
            'success': False,
            'error': None,
            'prompt': prompt[:200] + "..." if len(prompt) > 200 else prompt
        }

        try:
            # Сбор системных метрик
            metrics['system_metrics'] = await self._get_system_metrics()
            
            async with session.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout
            ) as response:
                if response.status != 200:
                    error = f"HTTP error {response.status}"
                    metrics['error'] = error
                    return {"error": error}, metrics
                
                result = await response.json()
                metrics.update({
                    'latency': perf_counter() - metrics['start_time'],
                    'success': True,
                    'output_tokens': result.get("tokens_predicted", 0)
                })
                
                # Парсинг JSON ответа
                try:
                    content = result["content"]
                    json_str = content[content.find('{'):]
                    parsed = json.loads(json_str.strip())
                    return parsed, metrics
                except (json.JSONDecodeError, KeyError) as e:
                    error = f"JSON parse error: {str(e)}"
                    metrics['error'] = error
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

    async def generate(self, prompts: List[str]) -> List[Dict]:
        """Пакетная обработка запросов"""
        batch_id = f"batch_{self.batch_counter:04d}"
        self.batch_counter += 1
        
        logger.info(f"Starting {batch_id} with {len(prompts)} prompts")
        
        # Сбор метрик
        start_metrics = await self._get_system_metrics()
        self.system_metrics.append(start_metrics)
        
        # Создание задач
        tasks = [
            self._send_request(self.session, prompt, f"{batch_id}_{i:04d}")
            for i, prompt in enumerate(prompts)
        ]
        
        # Выполнение
        results = await asyncio.gather(*tasks)
        responses, metrics = zip(*results)
        
        # Логирование результатов
        self._log_batch_metrics(batch_id, metrics)
        
        return list(responses)

    def _log_batch_metrics(self, batch_id: str, metrics: List[dict]):
        """Логирование метрик батча"""
        report = {
            "batch_id": batch_id,
            "timestamp": datetime.now().isoformat(),
            "total_requests": len(metrics),
            "success_rate": sum(m['success'] for m in metrics) / len(metrics),
            "latency_stats": {
                "min": min(m['latency'] for m in metrics),
                "max": max(m['latency'] for m in metrics),
                "mean": np.mean([m['latency'] for m in metrics]),
                "p95": np.percentile([m['latency'] for m in metrics], 95)
            },
            "token_stats": {
                "output": sum(m.get('output_tokens', 0) for m in metrics)
            }
        }
        
        logger.info(f"Batch processing metrics: {json.dumps(report, indent=2, ensure_ascii=False)}")

    async def close(self):
        """Закрытие соединений"""
        await self.session.close()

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
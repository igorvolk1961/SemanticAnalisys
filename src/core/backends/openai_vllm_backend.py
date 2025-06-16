# core/backends/openai_vllm_backend.py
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
from winpty import PtyProcess
import subprocess
import time

from .openai_vllm_common import BaseOpenAIvLLMBackend, SystemMetrics, SSHTunnel



class OpenAIvLLMBackend(BaseOpenAIvLLMBackend):
    def __init__(self,
                 logging_config: Dict[str, Any],
                 model_config: Dict[str, Any]):
        
        super().__init__(
            base_url=model_config.get('base_url'),
            api_key=model_config.get('api_key', "EMPTY"),
            model_name=model_config.get('model_name'),
            timeout=model_config.get('timeout', 300),
            remote_host=model_config.get('remote_host'),
            remote_port=model_config.get('remote_port'),
            ssh_user=model_config.get('ssh_user'),
            ssh_password=model_config.get('ssh_password'),
            vllm_port=model_config.get('vllm_port', 8000),
            pre_password_delay=model_config.get('pre_password_delay', 4),
            post_password_delay=model_config.get('post_password_delay', 10),
            connection_timeout=model_config.get('connection_timeout', 5),
            retry_delay=model_config.get('retry_delay', 3),
            max_attempts=model_config.get('max_attempts', 5),
            # Generation parameters
            temperature=model_config.get('temperature', 1.0),
            top_p=model_config.get('top_p', 0.9),
            top_k=model_config.get('top_k', 50),
            max_tokens=model_config.get('max_tokens', 3000),
            frequency_penalty=model_config.get('frequency_penalty', 0),
            presence_penalty=model_config.get('presence_penalty', 0),
            n=model_config.get('n', 1),
            max_num_seqs=model_config.get('max_num_seqs', 10),
            **model_config.get('chat_template_kwargs', {})
        )

        # Инициализация метрик
        self.request_metrics = defaultdict(dict)
        self.system_metrics = []
        self.batch_counter = 0
        self.num_request = 0

    async def _get_system_metrics(self) -> SystemMetrics:
        """Сбор системных метрик"""
        return SystemMetrics(
            cpu_usage=psutil.cpu_percent(),
            ram_usage=psutil.virtual_memory().percent
        )

    async def _ensure_session(self):
        """Асинхронная инициализация сессии"""
        if self.session is None:
            self.session = aiohttp.ClientSession()

    async def _send_request(self, message: str, request_id: str) -> Dict:
        """Отправка запроса к vLLM через OpenAI-compatible API"""
        # Ensure session is initialized
        await self._ensure_session()
        
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        # Count input tokens
        input_text = f"You are a helpful assistant.{message}"
        input_tokens = len(self.tokenizer.encode(input_text) if hasattr(self, 'tokenizer') else input_text.split())
        
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": message}
            ],
            **self._get_generation_params()
        }

        metrics = {
            'start_time': perf_counter(),
            'success': False,
            'error': None,
            'prompt': message[:200] + "..." if len(message) > 200 else message,
            'input_tokens': input_tokens
        }

        try:
            # Сбор системных метрик
            metrics['system_metrics'] = await self._get_system_metrics()
            
            async with self.session.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout
            ) as response:
                logger.info(f"Response number: {self.num_request}")
                self.num_request += 1
                if self.num_request % 100 == 0:
                    logger.info(f"Number of requests: {self.num_request}")
                if response.status != 200:
                    error_body = await response.text()
                    error = f"HTTP error {response.status}: {error_body}"
                    logger.error(f"Request failed: {error}")
                    logger.error(f"Request payload: {json.dumps(payload, indent=2, ensure_ascii=False)}")
                    metrics.update({
                        'error': error,
                        'latency': perf_counter() - metrics['start_time']
                    })
                    return {
                        "error": error,
                        "success": False
                    }, metrics

                result = await response.json()
                
                # Get output tokens count
                output_tokens = result.get("usage", {}).get("completion_tokens", 0)
                if output_tokens == 0 and hasattr(self, 'tokenizer'):
                    output_text = result["choices"][0]["message"]["content"]
                    output_tokens = len(self.tokenizer.encode(output_text))
                
                metrics.update({
                    'latency': perf_counter() - metrics['start_time'],
                    'success': True,
                    'output_tokens': output_tokens
                })
                
                # Парсинг JSON ответа
                try:
                    content = result["choices"][0]["message"]["content"]
                    json_str = content[content.find('{'):content.rfind('}')+1].replace('\\', '')
                    parsed = json.loads(json_str.strip())
                    parsed["success"] = True
                    return parsed, metrics
                except (json.JSONDecodeError, KeyError, IndexError) as e:
                    error = f"JSON parse error: {str(e)}"
                    metrics.update({
                        'error': error,
                        'latency': perf_counter() - metrics['start_time']
                    })
                    return {
                        "error": error,
                        "raw_response": content if 'content' in locals() else None,
                        "success": False
                    }, metrics

        except Exception as e:
            error = str(e)
            metrics.update({
                'error': error,
                'latency': perf_counter() - metrics['start_time']
            })
            logger.error(f"Request {request_id} failed: {error}")
            return {
                "error": error,
                "success": False
            }, metrics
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
            self._send_request(prompt, f"{batch_id}_{i:04d}")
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
        
        logger.info(f"Batch processing metrics: {json.dumps(report, indent=2, ensure_ascii=False)}")

    def _setup_openai_logging(self, config: Dict[str, Any]):
        """Настройка логирования для OpenAI API"""
        log_level = config.get('level', 'INFO')
        
        # Настройка логгера HTTP-клиента
        class HTTPLogFilter(logging.Filter):
            def filter(self, record):
                return "aiohttp.client" in record.name

        class HTTPLogHandler(logging.Handler):
            def emit(self, record):
                try:
                    msg = self.format(record)
                    logger.log(record.levelname, f"[OpenAI API] {msg}")
                except Exception:
                    self.handleError(record)

        # Настройка логгера aiohttp
        aiohttp_logger = logging.getLogger("aiohttp.client")
        aiohttp_logger.setLevel(log_level)
        aiohttp_logger.addHandler(HTTPLogHandler())
        aiohttp_logger.addFilter(HTTPLogFilter())
        aiohttp_logger.propagate = False

    async def close(self):
        """Закрытие соединений"""
        if self.session:
            await self.session.close()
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
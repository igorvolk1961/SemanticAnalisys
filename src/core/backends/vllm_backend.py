# core/backends/vllm_backend.py
import json
import logging
import os
from typing import Dict, Any, List
import numpy as np
from loguru import logger
import psutil
from time import perf_counter
import asyncio
import aiohttp
from datetime import datetime

from .base_backend import BaseBackend, VerificationResult

class VLLMBackend(BaseBackend):
    def __init__(self,
                 logging_config: Dict[str, Any],
                 model_config: Dict[str, Any]):
        
        # Базовые параметры
        self.model_name = model_config.get('model_name')
        self.base_url = model_config.get('base_url')
        self.api_key = model_config.get('api_key', "EMPTY")
        self.timeout = model_config.get('timeout', 300)
        
        # Параметры генерации
        self.temperature = model_config.get('temperature', 1.0)
        self.top_p = model_config.get('top_p', 0.9)
        self.top_k = model_config.get('top_k', 50)
        self.max_tokens = model_config.get('max_tokens', 3000)
        self.frequency_penalty = model_config.get('frequency_penalty', 0)
        self.presence_penalty = model_config.get('presence_penalty', 0)
        self.n = model_config.get('n', 1)
        self.max_num_seqs = model_config.get('max_num_seqs', 10)
        
        # Initialize session
        self.session = None
        self.async_session = None
        
        # Инициализация метрик
        self.request_metrics = {}
        self.system_metrics = []
        self.batch_counter = 0
        self.num_request = 0

    def _get_generation_params(self) -> Dict[str, Any]:
        """Get generation parameters from model config"""
        params = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "n": self.n,
            "max_num_seqs": self.max_num_seqs
        }
        
        # Log generation parameters
        logger.debug(f"Generation parameters: {json.dumps(params, indent=2, ensure_ascii=False)}")
            
        return params

    async def _get_system_metrics(self) -> Dict[str, float]:
        """Сбор системных метрик"""
        return {
            "cpu_usage": psutil.cpu_percent(),
            "ram_usage": psutil.virtual_memory().percent
        }

    async def _ensure_session(self):
        """Асинхронная инициализация сессии"""
        if self.async_session is None:
            self.async_session = aiohttp.ClientSession()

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
        input_tokens = len(input_text.split())
        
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
            
            async with self.async_session.post(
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
                
                metrics.update({
                    'latency': perf_counter() - metrics['start_time'],
                    'success': True,
                    'output_tokens': output_tokens
                })
                
                return result, metrics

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
        valid_metrics = [m for m in metrics if 'latency' in m]
        
        if not valid_metrics:
            logger.warning(f"No valid latency metrics found for batch {batch_id}")
            report = {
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

    async def close(self):
        """Закрытие соединений"""
        if self.async_session:
            await self.async_session.close()
            self.async_session = None

    def save_metrics(self, output_dir: str):
        """Сохранение всех метрик"""
        metrics_file = os.path.join(output_dir, "full_metrics.json")
        with open(metrics_file, 'w') as f:
            json.dump({
                "request_metrics": self.request_metrics,
                "system_metrics": self.system_metrics
            }, f, indent=2, ensure_ascii=False)

    @classmethod
    def from_config(cls, logging_config: Dict[str, Any], model_config: Dict[str, Any]) -> 'VLLMBackend':
        """Create backend instance from config"""
        return cls(logging_config=logging_config, model_config=model_config)            
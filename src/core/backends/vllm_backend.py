# core/backends/vllm_backend.py
import json
import uuid
import asyncio
import os
from datetime import datetime
from time import perf_counter
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np
import psutil
import torch
from vllm import AsyncLLMEngine, SamplingParams, AsyncEngineArgs
from transformers import AutoTokenizer
from loguru import logger
import logging

@dataclass
class SystemMetrics:
    cpu_usage: float
    ram_usage: float
    gpu_usage: Optional[float] = None
    gpu_memory: Optional[float] = None

class VLLMBackend:
    def __init__(self, 
                 model_name: str,
                 logging_config: Dict[str, Any],
                 dtype: str = "auto",
                 tensor_parallel_size: int = 1,
                 max_model_len: int = 2048,
                 max_num_seqs: int = 256,
                 temperature: float = 0.7,
                 top_p: float = 0.9,
                 max_tokens: int = 1024,
                 gpu_memory_utilization: float = 0.9):
        
        # Инициализация движка
        self.engine_args = AsyncEngineArgs(
            model=model_name,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            disable_log_stats=False,
            enable_chunked_prefill=True,
            max_num_batched_tokens=max_model_len * max_num_seqs
        )
        
        self.engine = AsyncLLMEngine.from_engine_args(self.engine_args)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Настройка логирования vLLM
        self._setup_vllm_logging(logging_config)
        
        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            skip_special_tokens=True
        )
        
        # Инициализация метрик
        self.request_metrics = defaultdict(dict)
        self.system_metrics = []
        self.batch_counter = 0

    def _setup_vllm_logging(self, config: Dict[str, Any]):
        """Интеграция логирования vLLM с общей системой"""
        # Уровень логирования из конфига
        log_level = config.get('level', 'INFO')
        
        # Перенаправляем логи vLLM через loguru
        class VLLMLogHandler(logging.Handler):
            def emit(self, record):
                try:
                    msg = self.format(record)
                    logger.log(record.levelname, f"[vLLM] {msg}")
                except Exception:
                    self.handleError(record)

        vllm_logger = logging.getLogger("vllm")
        vllm_logger.setLevel(log_level)
        vllm_logger.handlers = [VLLMLogHandler()]
        vllm_logger.propagate = False

    async def _get_system_metrics(self) -> SystemMetrics:
        """Сбор системных метрик"""
        cpu = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent

        gpu_usage = None
        gpu_memory = None

        if torch.cuda.is_available():
            try:
                # Инициализируем CUDA контекст явно
                torch.cuda.init()

                # Получаем общее количество памяти на GPU
                total_memory = torch.cuda.get_device_properties(0).total_memory
                allocated_memory = torch.cuda.memory_allocated()

                gpu_usage = torch.cuda.utilization()

                if total_memory > 0:
                    gpu_memory = allocated_memory / total_memory
                else:
                    logger.warning("Total GPU memory is 0, skipping memory calculation")
                    gpu_memory = None

            except Exception as e:
                logger.error(f"Error getting GPU metrics: {str(e)}")
                gpu_usage = None
                gpu_memory = None

        return SystemMetrics(
            cpu_usage=cpu,
            ram_usage=ram,
            gpu_usage=gpu_usage,
            gpu_memory=gpu_memory
        )

    async def _process_single_request(self, 
                                    prompt: str, 
                                    request_id: str) -> (Dict, dict):
        """Обработка одного запроса"""
        metrics = {
            'request_id': request_id,
            'start_time': perf_counter(),
            'success': False,
            'error': None,
            'prompt': prompt[:200] + "..." if len(prompt) > 200 else prompt
        }
        
        try:
            logger.debug(f"Starting request {request_id}")
            
            # Сбор системных метрик
            metrics['system_metrics'] = await self._get_system_metrics()
            
            # Токенизация промпта
            input_ids = self.tokenizer.encode(prompt)
            metrics.update({
                'input_tokens': len(input_ids),
                'output_tokens': 0
            })
            
            # Генерация ответа
            output_generator = self.engine.generate(
                prompt,
                self.sampling_params,
                request_id=request_id
            )
            
            async for output in output_generator:
                final_output = output
            
            # Обработка результатов
            completion = final_output.outputs[0].text
            metrics.update({
                'output_tokens': len(final_output.outputs[0].token_ids),
                'latency': perf_counter() - metrics['start_time'],
                'success': True
            })
            
            # Парсинг JSON
            try:
                json_str = completion[completion.find('{'):]
                result = json.loads(json_str.strip())
            except (json.JSONDecodeError, ValueError) as e:
                result = {"error": f"JSON parse error: {str(e)}", "raw": completion}
                metrics['error'] = str(e)
                logger.warning(f"JSON error in {request_id}: {str(e)}")
            
            return result, metrics
            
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
            self._process_single_request(prompt, f"{batch_id}_{i:04d}")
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
                "input": sum(m['input_tokens'] for m in metrics),
                "output": sum(m['output_tokens'] for m in metrics)
            }
        }
        
        logger.info(f"Batch processing metrics: {json.dumps(report, indent=2)}")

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
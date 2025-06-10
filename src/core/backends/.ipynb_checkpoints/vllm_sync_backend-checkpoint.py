# core/backends/vllm_backend_sync.py
import json
import os
import uuid
from datetime import datetime
from time import perf_counter
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import psutil
import torch
from tqdm import tqdm
from vllm import LLMEngine, SamplingParams, EngineArgs
from vllm.engine.arg_utils import EngineMetrics
from transformers import AutoTokenizer
from loguru import logger
import logging

@dataclass
class SystemMetrics:
    cpu_usage: float
    ram_usage: float
    gpu_usage: Optional[float] = None
    gpu_memory: Optional[float] = None

class VLLMBackendSync:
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
                 gpu_memory_utilization: float = 0.9,
                 show_progress: bool = True):
        
        self.engine_args = EngineArgs(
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
        
        self.engine = LLMEngine.from_engine_args(self.engine_args)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.show_progress = show_progress
        
        self._setup_vllm_logging(logging_config)
        
        self.sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            skip_special_tokens=True
        )
        
        self.request_metrics = defaultdict(dict)
        self.system_metrics = []
        self.batch_counter = 0
        self.total_processed = 0

    def _setup_vllm_logging(self, config: Dict[str, Any]):
        """Настройка логирования vLLM"""
        log_level = config.get('level', 'INFO')
        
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

    def _get_system_metrics(self) -> SystemMetrics:
        """Сбор системных метрик"""
        cpu = psutil.cpu_percent()
        ram = psutil.virtual_memory().percent

        gpu_usage = None
        gpu_memory = None

        if torch.cuda.is_available():
            try:
                torch.cuda.init()
                device = torch.cuda.current_device()
                
                gpu_usage = torch.cuda.utilization(device)
                total_memory = torch.cuda.get_device_properties(device).total_memory
                allocated_memory = torch.cuda.memory_allocated(device)
                gpu_memory = allocated_memory / total_memory if total_memory > 0 else None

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

    def _get_engine_stats(self) -> Dict[str, Any]:
        """Получение статистики движка"""
        stats = self.engine.stats()
        return {
            "running_seqs": stats.num_running_seqs,
            "waiting_seqs": stats.num_waiting_seqs,
            "swapped_seqs": stats.num_swapped_seqs,
            "gpu_cache_usage": f"{stats.gpu_cache_usage:.1%}",
            "cpu_cache_usage": f"{stats.cpu_cache_usage:.1%}",
            "throughput": f"{stats.throughput:.1f} tokens/s",
            "avg_prompt_tokens": stats.avg_prompt_throughput,
            "avg_generation_tokens": stats.avg_generation_throughput
        }

    def _process_batch(self, prompts: List[str], batch_id: str) -> List[Dict]:
        """Обработка батча запросов с расширенным логированием"""
        # Сбор метрик системы
        system_metrics = self._get_system_metrics()
        self.system_metrics.append(system_metrics)
        
        # Инициализация запросов
        request_ids = []
        outputs = []
        
        for i, prompt in enumerate(prompts):
            request_id = f"{batch_id}_{i:04d}"
            request_ids.append(request_id)
            
            input_ids = self.tokenizer.encode(prompt)
            prompt_tokens = len(input_ids)
            
            self.request_metrics[request_id] = {
                'request_id': request_id,
                'start_time': perf_counter(),
                'prompt_tokens': prompt_tokens,
                'prompt_chars': len(prompt),
                'output_tokens': 0,
                'output_chars': 0,
                'system_metrics': asdict(system_metrics),
                'engine_stats': None,
                'success': False,
                'error': None
            }
            
            self.engine.add_request(
                request_id,
                prompt,
                self.sampling_params
            )
        
        # Настройка прогресс-бара
        total_requests = len(prompts)
        pbar = tqdm(
            total=total_requests,
            desc=f"Batch {batch_id}",
            disable=not self.show_progress,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
        )
        
        # Обработка запросов
        completed = 0
        while self.engine.has_unfinished_requests():
            step_outputs = self.engine.step()
            engine_stats = self._get_engine_stats()
            
            # Обновление прогресса
            new_completed = len(step_outputs)
            completed += new_completed
            pbar.update(new_completed)
            
            # Логирование состояния движка
            logger.debug(
                f"Engine state: "
                f"Running: {engine_stats['running_seqs']} | "
                f"Waiting: {engine_stats['waiting_seqs']} | "
                f"Throughput: {engine_stats['throughput']}"
            )
            
            # Обработка результатов шага
            for output in step_outputs:
                request_id = output.request_id
                metrics = self.request_metrics[request_id]
                
                # Обновление метрик
                output_text = output.outputs[0].text
                output_tokens = len(output.outputs[0].token_ids)
                
                metrics.update({
                    'output_tokens': output_tokens,
                    'output_chars': len(output_text),
                    'latency': perf_counter() - metrics['start_time'],
                    'engine_stats': engine_stats,
                    'success': True
                })
                
                # Логирование размера промпта и ответа
                logger.info(
                    f"Request {request_id} completed: "
                    f"Prompt: {metrics['prompt_tokens']} tokens, {metrics['prompt_chars']} chars | "
                    f"Output: {metrics['output_tokens']} tokens, {metrics['output_chars']} chars | "
                    f"Latency: {metrics['latency']:.2f}s"
                )
                
                outputs.append(output)
        
        pbar.close()
        self.total_processed += total_requests
        
        # Формирование результатов
        results = []
        for output in outputs:
            request_id = output.request_id
            output_text = output.outputs[0].text
            
            try:
                # Парсинг JSON ответа
                json_str = output_text[output_text.find('{'):]
                result = json.loads(json_str.strip())
            except (json.JSONDecodeError, ValueError) as e:
                result = {"error": f"JSON parse error: {str(e)}", "raw": output_text}
                self.request_metrics[request_id].update({
                    'error': str(e),
                    'success': False
                })
                logger.warning(f"JSON parse failed for {request_id}: {str(e)}")
            
            results.append(result)
        
        return results

    def generate(self, prompts: List[str]) -> List[Dict]:
        """Основной метод генерации"""
        batch_id = f"batch_{self.batch_counter:04d}"
        self.batch_counter += 1
        
        logger.info(
            f"Starting batch {batch_id} with {len(prompts)} prompts | "
            f"Total processed: {self.total_processed}"
        )
        
        # Обработка батча
        results = self._process_batch(prompts, batch_id)
        
        # Логирование метрик батча
        self._log_batch_metrics(batch_id)
        
        return results

    def _log_batch_metrics(self, batch_id: str):
        """Логирование агрегированных метрик батча"""
        batch_metrics = [
            m for rid, m in self.request_metrics.items() 
            if rid.startswith(batch_id)
        ]
        
        if not batch_metrics:
            return
        
        successful = [m for m in batch_metrics if m['success']]
        success_rate = len(successful) / len(batch_metrics) if batch_metrics else 0
        
        report = {
            "batch_id": batch_id,
            "timestamp": datetime.now().isoformat(),
            "total_requests": len(batch_metrics),
            "success_rate": success_rate,
            "prompt_stats": {
                "total_tokens": sum(m['prompt_tokens'] for m in batch_metrics),
                "avg_tokens": np.mean([m['prompt_tokens'] for m in batch_metrics]),
                "total_chars": sum(m['prompt_chars'] for m in batch_metrics),
                "avg_chars": np.mean([m['prompt_chars'] for m in batch_metrics])
            },
            "output_stats": {
                "total_tokens": sum(m.get('output_tokens', 0) for m in batch_metrics),
                "avg_tokens": np.mean([m.get('output_tokens', 0) for m in batch_metrics]),
                "total_chars": sum(m.get('output_chars', 0) for m in batch_metrics),
                "avg_chars": np.mean([m.get('output_chars', 0) for m in batch_metrics])
            }
        }
        
        if successful:
            latencies = [m['latency'] for m in successful]
            report["latency_stats"] = {
                "min": min(latencies),
                "max": max(latencies),
                "mean": np.mean(latencies),
                "p95": np.percentile(latencies, 95)
            }
        
        logger.info(f"Batch metrics:\n{json.dumps(report, indent=2, ensure_ascii=False)}")
        
        # Логирование статистики движка
        engine_stats = batch_metrics[-1]['engine_stats']  # Последнее состояние
        if engine_stats:
            logger.info(
                f"Final engine stats: "
                f"Throughput: {engine_stats['throughput']} | "
                f"GPU cache: {engine_stats['gpu_cache_usage']} | "
                f"CPU cache: {engine_stats['cpu_cache_usage']}"
            )

    def save_metrics(self, output_dir: str) -> str:
        """Сохранение полных метрик"""
        os.makedirs(output_dir, exist_ok=True)
        metrics_file = os.path.join(output_dir, f"metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        full_metrics = {
            "requests": dict(self.request_metrics),
            "system_metrics": [asdict(m) for m in self.system_metrics],
            "total_processed": self.total_processed
        }
        
        with open(metrics_file, 'w') as f:
            json.dump(full_metrics, f, indent=2)
        
        logger.info(f"Metrics saved to {metrics_file}")
        return metrics_file
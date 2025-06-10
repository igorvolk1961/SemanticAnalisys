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

from core.backends.openai_vllm_common import BaseOpenAIvLLMBackend, SystemMetrics, SSHTunnel



class OpenAIvLLMSyncBackend(BaseOpenAIvLLMBackend):
    def __init__(self,
                 base_url: str = None,
                 api_key: str = "EMPTY",
                 model_name: str = "gpt-3.5-turbo",
                 timeout: int = 300,
                 remote_host: str = None,
                 remote_port: int = None,
                 ssh_user: str = None,
                 ssh_password: str = None,
                 vllm_port: int = 8000,
                 pre_password_delay: int = 4,
                 post_password_delay: int = 10,
                 connection_timeout: int = 5,
                 retry_delay: int = 3,
                 max_attempts: int = 5,
                 # Generation parameters
                 temperature: float = 1.0,
                 top_p: float = 0.9,
                 top_k: int = 50,
                 max_tokens: int = 2000,
                 frequency_penalty: float = 0,
                 presence_penalty: float = 0,
                 n: int = 1,
                 max_num_seqs: int = 10,
                 **kwargs):
        
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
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
            max_attempts=max_attempts,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            n=n,
            max_num_seqs=max_num_seqs,
            **kwargs
        )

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
            **self._get_generation_params()
        }

        metrics = {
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
                logger.error(f"Request payload: {json.dumps(payload, indent=2, ensure_ascii=False)}")
                metrics.update({
                    'error': error,
                    'latency': perf_counter() - metrics['start_time']
                })
                return {
                    "error": error,
                    "success": False
                }, metrics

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

    def generate(self, prompts: List[str]) -> List[Dict]:
        """Пакетная обработка запросов"""
        
        batch_id = f"batch_{self.batch_counter:04d}"
        self.batch_counter += 1
        
        logger.info(f"Starting {batch_id} with {len(prompts)} prompts")
        
        # Сбор метрик
        start_metrics = self._get_system_metrics()
        self.system_metrics.append(start_metrics)
        
        # Ensure session is initialized
        self._ensure_session()
        
        max_num_seqs = self.model_config.get('max_num_seqs', 10)
        results = []
        metrics = []
        
        # Разбиваем запросы на пачки по max_num_seqs
        for i in range(0, len(prompts), max_num_seqs):
            batch_prompts = prompts[i:i + max_num_seqs]
            batch_metrics = []
            
            # Инициализация метрик для каждого запроса в пачке
            batch_request_metrics = []
            for j, prompt in enumerate(batch_prompts):
                request_id = f"{batch_id}_{i+j:04d}"
                metric = {
                    'start_time': perf_counter(),
                    'success': False,
                    'error': None,
                    'prompt': prompt[:200] + "..." if len(prompt) > 200 else prompt,
                    'system_metrics': self._get_system_metrics()
                }
                batch_request_metrics.append((request_id, metric))
            
            # Отправляем запросы по одному в рамках батча
            for j, (request_id, metric) in enumerate(batch_request_metrics):
                prompt = batch_prompts[j]
                url = f"{self.base_url}/chat/completions"
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}"
                }
                
                payload = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    **self._get_generation_params()
                }
                
                try:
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
                        logger.error(f"Request payload: {json.dumps(payload, indent=2, ensure_ascii=False)}")
                        
                        metric.update({
                            'error': error,
                            'latency': perf_counter() - metric['start_time']
                        })
                        self.request_metrics[request_id] = metric
                        metrics.append(metric)
                        results.append({
                            "error": error,
                            "success": False
                        })
                        continue
                    
                    result = response.json()
                    
                    try:
                        content = result["choices"][0]["message"]["content"]
                        json_str = content[content.find('{'):]
                        parsed = json.loads(json_str.strip())
                        parsed["success"] = True
                        
                        metric.update({
                            'latency': perf_counter() - metric['start_time'],
                            'success': True,
                            'output_tokens': result.get("usage", {}).get("completion_tokens", 0)
                        })
                        
                        results.append(parsed)
                    except (json.JSONDecodeError, KeyError, IndexError) as e:
                        error = f"JSON parse error: {str(e)}"
                        metric.update({
                            'error': error,
                            'latency': perf_counter() - metric['start_time']
                        })
                        results.append({
                            "error": error,
                            "raw_response": content if 'content' in locals() else None,
                            "success": False
                        })
                    
                    self.request_metrics[request_id] = metric
                    metrics.append(metric)
                    
                except Exception as e:
                    error = str(e)
                    metric.update({
                        'error': error,
                        'latency': perf_counter() - metric['start_time']
                    })
                    logger.error(f"Request {request_id} failed: {error}")
                    self.request_metrics[request_id] = metric
                    metrics.append(metric)
                    results.append({
                        "error": error,
                        "success": False
                    })
            
        # Логирование результатов всего батча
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
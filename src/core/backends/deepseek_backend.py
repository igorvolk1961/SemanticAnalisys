# core/backends/deepseek_backend.py
import json
import os
import logging
import requests
from datetime import datetime
from time import perf_counter
from collections import defaultdict
from typing import List, Dict, Any
import numpy as np
from loguru import logger

class DeepSeekBackend:
    def __init__(self,
                 logging_config: Dict[str, Any],
                 model_config: Dict[str, Any],
                 base_url: str = "https://api.deepseek.com/v1",
                 api_key: str = "",
                 model_name: str = "deepseek-chat",
                 timeout: int = 300):
        
        self.base_url = base_url
        self.model_name = model_name
        # Try to get API key from environment if not provided
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise ValueError("DeepSeek API key not provided and not found in environment")
        
        self.timeout = timeout
        self.session = None
        self.model_config = model_config
        
        # Настройка логирования
        self._setup_logging(logging_config)

        # Инициализация метрик
        self.request_metrics = defaultdict(dict)
        self.system_metrics = []
        self.batch_counter = 0
        self.num_request = 0

    def _get_generation_params(self) -> Dict[str, Any]:
        """Get generation parameters from model config"""
        return {
            "temperature": self.model_config.get("temperature", 1.0),
            "top_p": self.model_config.get("top_p", 0.9),
            "max_tokens": self.model_config.get("max_tokens", 2000),
            "frequency_penalty": self.model_config.get("frequency_penalty", 0),
            "presence_penalty": self.model_config.get("presence_penalty", 0),
            "n": self.model_config.get("n", 1)
        }

    def _ensure_session(self):
        """Синхронная инициализация сессии"""
        if self.session is None:
            self.session = requests.Session()

    def _send_request(self, message: str, request_id: str) -> Dict:
        """Отправка запроса к DeepSeek API"""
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
                parsed.update({
                    "success": True
                })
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
            logger.error(f"Request failed: {error}")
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

    def _setup_logging(self, config: Dict[str, Any]):
        """Настройка логирования"""
        log_level = config.get('level', 'INFO')
        
        class HTTPLogFilter(logging.Filter):
            def filter(self, record):
                return "requests" in record.name

        class HTTPLogHandler(logging.Handler):
            def emit(self, record):
                try:
                    msg = self.format(record)
                    logger.log(record.levelname, f"[DeepSeek API] {msg}")
                except Exception:
                    self.handleError(record)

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

    def save_metrics(self, output_dir: str):
        """Сохранение метрик"""
        metrics_file = os.path.join(output_dir, "full_metrics.json")
        with open(metrics_file, 'w') as f:
            json.dump({
                "requests": self.request_metrics,
                "system_metrics": self.system_metrics
            }, f, indent=2)
        
        logger.info(f"Saved full metrics to {metrics_file}")
        return metrics_file 
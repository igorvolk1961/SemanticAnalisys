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
import requests

@dataclass
class SystemMetrics:
    cpu_usage: float
    ram_usage: float

class SSHTunnel:
    def __init__(self, ssh_host, ssh_port, ssh_user, ssh_password, vllm_port, timeouts):
        self.ssh_host = ssh_host
        self.ssh_port = ssh_port
        self.ssh_user = ssh_user
        self.ssh_password = ssh_password
        self.vllm_port = vllm_port
        self.timeouts = timeouts
        self.pty = None

    def _read_with_timeout(self, timeout=0.5):
        """Read from PTY with timeout"""
        import select
        if select.select([self.pty.fd], [], [], timeout)[0]:
            try:
                return self.pty.read()
            except Exception as e:
                logging.error(f"Error reading from PTY: {e}")
                return None
        return None

    def start(self):
        logging.info("Starting SSH tunnel...")
        cmd = [
            "ssh",
            "-v",
            "-o", "StrictHostKeyChecking=no",
            "-o", "PasswordAuthentication=yes",
            "-o", "PubkeyAuthentication=no",
            "-N",  # Just forward ports, don't execute a remote command
            "-L", f"{self.vllm_port}:localhost:{self.vllm_port}",
            f"{self.ssh_user}@{self.ssh_host}",
            "-p", str(self.ssh_port)
        ]
        
        full_command = " ".join(cmd)
        logging.info("="*50)
        logging.info("Full SSH command:")
        logging.info(full_command)
        logging.info("="*50)
        
        # Запускаем SSH через winpty
        self.pty = PtyProcess.spawn(cmd)
        logging.info("Process started, waiting for password prompt...")
        
        # Ждем запроса пароля
        output = ""
        start_time = time.time()
        while time.time() - start_time < self.timeouts["pre_password_delay"]:
            try:
                chunk = self.pty.read()
                if chunk:
                    output += chunk
                    logging.info(f"SSH output: {chunk.strip()}")
                    if "password:" in chunk.lower():
                        # Отправляем пароль
                        logging.info(f"Password prompt detected, sending password (length: {len(self.ssh_password)})")
                        self.pty.write(f"{self.ssh_password}\n")  # Добавляем \n для явного перевода строки
                        logging.info("Password sent")
                        break
            except Exception as e:
                logging.error(f"Error reading from pty: {e}")
                self.stop()
                raise RuntimeError(f"Failed to read from pty: {e}")
            time.sleep(0.1)
        
        # Ждем подтверждения подключения
        auth_success = False
        port_listening = False
        start_time = time.time()
        while time.time() - start_time < self.timeouts["post_password_delay"]:
            try:
                chunk = self.pty.read()
                if chunk:
                    output += chunk
                    logging.info(f"SSH output: {chunk.strip()}")
                    if "Authenticated to" in chunk:
                        auth_success = True
                    if "Local forwarding listening on" in chunk:
                        port_listening = True
                    if auth_success and port_listening:
                        break
            except Exception as e:
                logging.error(f"Error reading from pty: {e}")
                break
            time.sleep(0.1)
        
        if not auth_success:
            logging.error("SSH authentication failed")
            logging.error(f"Full SSH output: {output}")
            self.stop()
            raise RuntimeError("SSH authentication failed")
        
        if not port_listening:
            logging.warning("Port forwarding status unclear, continuing anyway...")
        
        # Проверяем, что туннель работает, пробуем оба IPv4 и IPv6
        import socket
        max_attempts = self.timeouts["max_attempts"]
        for attempt in range(max_attempts):
            success = False
            logging.info(f"Attempting to connect to tunnel (attempt {attempt + 1})...")
            
            # Пробуем IPv4
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(self.timeouts["connection_timeout"])
                sock.connect(('127.0.0.1', self.vllm_port))
                sock.close()
                success = True
                logging.info("SSH tunnel established successfully (IPv4)")
            except Exception as e:
                logging.warning(f"IPv4 connection failed: {e}")
            
            # Пробуем IPv6
            if not success:
                try:
                    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
                    sock.settimeout(self.timeouts["connection_timeout"])
                    sock.connect(('::1', self.vllm_port))
                    sock.close()
                    success = True
                    logging.info("SSH tunnel established successfully (IPv6)")
                except Exception as e:
                    logging.warning(f"IPv6 connection failed: {e}")
            
            if success:
                return
            
            if attempt < max_attempts - 1:
                logging.warning(f"Connection attempt {attempt + 1} failed, retrying in {self.timeouts['retry_delay']} seconds...")
                time.sleep(self.timeouts["retry_delay"])
            else:
                logging.error(f"Failed to connect to tunnel after {max_attempts} attempts")
                self.stop()
                raise RuntimeError("SSH tunnel is not responding")

    def stop(self):
        if self.pty:
            logging.info("Stopping SSH tunnel...")
            try:
                self.pty.terminate()
            except:
                pass
            self.pty = None
            # На всякий случай убиваем все процессы ssh.exe
            subprocess.run(["taskkill", "/F", "/IM", "ssh.exe"], capture_output=True)
            logging.info("SSH tunnel stopped.")

class OpenAIvLLMBackend:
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
        
        # SSH tunnel parameters
        self.remote_host = model_config.get('remote_host')
        self.remote_port = model_config.get('remote_port')
        self.ssh_user = model_config.get('ssh_user')
        self.ssh_password = model_config.get('ssh_password')
        self.vllm_port = model_config.get('vllm_port', 8000)
        self.timeouts = {
            "pre_password_delay": model_config.get('pre_password_delay', 4),
            "post_password_delay": model_config.get('post_password_delay', 10),
            "connection_timeout": model_config.get('connection_timeout', 5),
            "retry_delay": model_config.get('retry_delay', 3),
            "max_attempts": model_config.get('max_attempts', 5)
        }
        
        # Initialize SSH tunnel if remote host is specified
        self.tunnel = None
        if self.remote_host:
            self.tunnel = SSHTunnel(
                ssh_host=self.remote_host,
                ssh_port=self.remote_port,
                ssh_user=self.ssh_user,
                ssh_password=self.ssh_password,
                vllm_port=self.vllm_port,
                timeouts=self.timeouts
            )
            self.tunnel.start()
            self.base_url = f"http://localhost:{self.vllm_port}/v1"
        
        # Initialize session
        self.session = requests.Session()
        if self.api_key:
            self.session.headers.update({"Authorization": f"Bearer {self.api_key}"})
        
        # Инициализация метрик
        self.request_metrics = defaultdict(dict)
        self.system_metrics = []
        self.batch_counter = 0
        self.num_request = 0
        self.async_session = None

    def __del__(self):
        if self.tunnel:
            self.tunnel.stop()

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

    async def _get_system_metrics(self) -> SystemMetrics:
        """Сбор системных метрик"""
        return SystemMetrics(
            cpu_usage=psutil.cpu_percent(),
            ram_usage=psutil.virtual_memory().percent
        )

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
        if self.tunnel:
            self.tunnel.stop()
            self.tunnel = None

    def save_metrics(self, output_dir: str):
        """Сохранение всех метрик"""
        metrics_file = os.path.join(output_dir, "full_metrics.json")
        with open(metrics_file, 'w') as f:
            json.dump({
                "request_metrics": self.request_metrics,
                "system_metrics": [vars(m) for m in self.system_metrics]
            }, f, indent=2, ensure_ascii=False) 
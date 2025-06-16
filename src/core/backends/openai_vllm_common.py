# core/backends/openai_vllm_common.py
import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Any, List
import numpy as np
import psutil
from loguru import logger
from winpty import PtyProcess
import yaml
import sys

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

class BaseOpenAIvLLMBackend:
    def __init__(self,
                 base_url: str = None,  # Will be constructed from host and port
                 api_key: str = "EMPTY",
                 model_name: str = "gpt-3.5-turbo",
                 timeout: int = 300,
                 remote_host: str = None,
                 remote_port: int = None,
                 ssh_user: str = None,
                 ssh_password: str = None,
                 vllm_port: int = 8000,  # Default vLLM server port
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
                 **kwargs):  # For any additional parameters
        
        self.vllm_port = vllm_port
        # Construct base URL using the port from config
        self.base_url = base_url if base_url else f"http://localhost:{vllm_port}/v1"
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.session = None
        self.tunnel = None
        
        # SSH tunnel configuration
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.ssh_user = ssh_user
        self.ssh_password = ssh_password
        self.timeouts = {
            "pre_password_delay": pre_password_delay,
            "post_password_delay": post_password_delay,
            "connection_timeout": connection_timeout,
            "retry_delay": retry_delay,
            "max_attempts": max_attempts
        }
        
        # Store all generation parameters
        self.model_config = {
            'model_name': model_name,
            'timeout': timeout,
            'api_key': api_key,
            'base_url': self.base_url,
            'temperature': temperature,
            'top_p': top_p,
            'top_k': top_k,
            'max_tokens': max_tokens,
            'frequency_penalty': frequency_penalty,
            'presence_penalty': presence_penalty,
            'n': n,
            'max_num_seqs': max_num_seqs,
            **kwargs  # Include any additional parameters
        }
        
        # Настройка логирования
        logger.remove()  # Удаляем все предыдущие обработчики
        logger.add(sys.stderr, level="INFO")  # Добавляем обработчик с уровнем по умолчанию

        # Инициализация метрик
        self.request_metrics = {}
        self.system_metrics = []
        self.batch_counter = 0
        self.num_request = 0

        # Инициализация туннеля
        if self.remote_host:
            try:
                self.tunnel = SSHTunnel(
                    ssh_host=self.remote_host,
                    ssh_port=self.remote_port,
                    ssh_user=self.ssh_user,
                    ssh_password=self.ssh_password,
                    vllm_port=self.vllm_port,
                    timeouts=self.timeouts
                )
                self.tunnel.start()
                # Обновляем base_url для использования туннеля
                self.base_url = f"http://localhost:{self.vllm_port}/v1"
                logger.info(f"SSH tunnel established, using base_url: {self.base_url}")
            except Exception as e:
                logger.error(f"Failed to establish SSH tunnel: {e}")
                if self.tunnel:
                    self.tunnel.stop()
                raise

    def _get_generation_params(self) -> Dict[str, Any]:
        """Get generation parameters from model config"""
        params = {
            "temperature": self.model_config.get("temperature", 1.0),
            "top_p": self.model_config.get("top_p", 0.9),
            "top_k": self.model_config.get("top_k", 50),
            "max_tokens": self.model_config.get("max_tokens", 2000),
            "frequency_penalty": self.model_config.get("frequency_penalty", 0),
            "presence_penalty": self.model_config.get("presence_penalty", 0),
            "n": self.model_config.get("n", 1)
        }
        
        # Add chat template parameters if they exist
        chat_template_kwargs = self.model_config.get("chat_template_kwargs")
        if chat_template_kwargs:
            params["chat_template_kwargs"] = chat_template_kwargs
        
        # Log generation parameters
        logger.debug(f"Generation parameters: {json.dumps(params, indent=2, ensure_ascii=False)}")
            
        return params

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
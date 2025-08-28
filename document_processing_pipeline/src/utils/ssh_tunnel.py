# src/utils/ssh_tunnel.py
import subprocess
import time
from loguru import logger
import socket
from winpty import PtyProcess


class SSHTunnel:
    """
    Управляет SSH-туннелем, запуская процесс ssh.exe через winpty.
    Автоматически обрабатывает аутентификацию по паролю.
    """
    
    def __init__(self, ssh_host: str, ssh_port: int, ssh_user: str, ssh_password: str, 
                 vllm_port: int, timeouts: dict):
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
                logger.error(f"Error reading from PTY: {e}")
                return None
        return None

    def start(self):
        """Запускает SSH-туннель."""
        logger.info("="*60)
        logger.info("НАЧАЛО УСТАНОВКИ SSH-ТУННЕЛЯ")
        logger.info("="*60)
        logger.info(f"Параметры подключения:")
        logger.info(f"  - SSH хост: {self.ssh_host}")
        logger.info(f"  - SSH порт: {self.ssh_port}")
        logger.info(f"  - SSH пользователь: {self.ssh_user}")
        logger.info(f"  - SSH пароль: {'*' * len(self.ssh_password)} (длина: {len(self.ssh_password)})")
        logger.info(f"  - vLLM порт: {self.vllm_port}")
        logger.info(f"  - Таймауты: {self.timeouts}")
        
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
        logger.info("="*60)
        logger.info("ПОЛНАЯ SSH КОМАНДА:")
        logger.info(full_command)
        logger.info("="*60)
        
        # Запускаем SSH через winpty
        logger.info("Запуск SSH процесса через winpty...")
        try:
            self.pty = PtyProcess.spawn(cmd)
            logger.info("✅ SSH процесс успешно запущен")
            logger.info(f"SSH процесс PID: {self.pty.pid}")
            logger.info(f"SSH процесс активен: {self.pty.isalive()}")
        except Exception as e:
            logger.error(f"❌ Ошибка запуска SSH процесса: {e}")
            raise RuntimeError(f"Failed to spawn SSH process: {e}")
        
        logger.info("Ожидание запроса пароля...")
        
        # Ждем запроса пароля
        output = ""
        start_time = time.time()
        password_prompt_found = False
        
        while time.time() - start_time < self.timeouts["pre_password_delay"]:
            try:
                chunk = self.pty.read()
                if chunk:
                    output += chunk
                    chunk_clean = chunk.strip()
                    logger.info(f"📥 SSH вывод: '{chunk_clean}'")
                    
                    # Проверяем различные варианты запроса пароля
                    if any(keyword in chunk.lower() for keyword in ["password:", "пароль:", "passphrase:"]):
                        password_prompt_found = True
                        logger.info("🔑 Обнаружен запрос пароля!")
                        logger.info(f"Отправка пароля (длина: {len(self.ssh_password)})...")
                        
                        # Отправляем пароль
                        self.pty.write(f"{self.ssh_password}\n")
                        logger.info("✅ Пароль отправлен")
                        break
                    elif "authenticity of host" in chunk.lower():
                        logger.info("🔐 Запрос подтверждения подлинности хоста")
                    elif "connection refused" in chunk.lower():
                        logger.error("❌ Соединение отклонено сервером")
                    elif "timeout" in chunk.lower():
                        logger.error("❌ Таймаут подключения")
                        
            except Exception as e:
                logger.error(f"❌ Ошибка чтения из pty: {e}")
                self.stop()
                raise RuntimeError(f"Failed to read from pty: {e}")
            time.sleep(0.1)
        
        if not password_prompt_found:
            logger.warning("⚠️ Запрос пароля не обнаружен в течение отведенного времени")
            logger.info(f"Полный вывод SSH: {output}")
        
        # Ждем подтверждения подключения
        logger.info("Ожидание подтверждения аутентификации...")
        auth_success = False
        port_listening = False
        start_time = time.time()
        
        while time.time() - start_time < self.timeouts["post_password_delay"]:
            try:
                chunk = self.pty.read()
                if chunk:
                    output += chunk
                    chunk_clean = chunk.strip()
                    logger.info(f"📥 SSH вывод: '{chunk_clean}'")
                    
                    if "authenticated to" in chunk.lower():
                        auth_success = True
                        logger.info("✅ Аутентификация успешна!")
                    if "local forwarding listening on" in chunk.lower():
                        port_listening = True
                        logger.info("✅ Проброс портов активен!")
                    if "permission denied" in chunk.lower():
                        logger.error("❌ Доступ запрещен - неверный пароль или пользователь")
                    if "connection closed" in chunk.lower():
                        logger.error("❌ Соединение закрыто сервером")
                    
                    if auth_success and port_listening:
                        logger.info("🎉 SSH-туннель полностью установлен!")
                        break
                        
            except Exception as e:
                logger.error(f"❌ Ошибка чтения из pty: {e}")
                break
            time.sleep(0.1)
        
        if not auth_success:
            logger.error("❌ SSH аутентификация не удалась")
            logger.error(f"Полный вывод SSH: {output}")
            self.stop()
            raise RuntimeError("SSH authentication failed")
        
        if not port_listening:
            logger.warning("⚠️ Статус проброса портов неясен, продолжаем...")
        
        # Проверяем, что туннель работает
        logger.info("Проверка работоспособности туннеля...")
        max_attempts = self.timeouts["max_attempts"]
        
        for attempt in range(max_attempts):
            success = False
            logger.info(f"🔍 Попытка подключения к туннелю (попытка {attempt + 1}/{max_attempts})...")
            
            # Пробуем IPv4
            try:
                logger.info(f"  - Попытка IPv4 подключения к 127.0.0.1:{self.vllm_port}")
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(self.timeouts["connection_timeout"])
                sock.connect(('127.0.0.1', self.vllm_port))
                sock.close()
                success = True
                logger.info("✅ SSH-туннель успешно установлен (IPv4)")
            except Exception as e:
                logger.warning(f"  - IPv4 подключение не удалось: {e}")
            
            # Пробуем IPv6
            if not success:
                try:
                    logger.info(f"  - Попытка IPv6 подключения к ::1:{self.vllm_port}")
                    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
                    sock.settimeout(self.timeouts["connection_timeout"])
                    sock.connect(('::1', self.vllm_port))
                    sock.close()
                    success = True
                    logger.info("✅ SSH-туннель успешно установлен (IPv6)")
                except Exception as e:
                    logger.warning(f"  - IPv6 подключение не удалось: {e}")
            
            if success:
                logger.info("="*60)
                logger.info("SSH-ТУННЕЛЬ УСПЕШНО УСТАНОВЛЕН!")
                logger.info(f"Локальный порт: {self.vllm_port}")
                logger.info(f"Удаленный порт: {self.vllm_port}")
                logger.info("="*60)
                return
            
            if attempt < max_attempts - 1:
                logger.warning(f"⚠️ Попытка {attempt + 1} не удалась, повтор через {self.timeouts['retry_delay']} сек...")
                time.sleep(self.timeouts["retry_delay"])
            else:
                logger.error(f"❌ Не удалось подключиться к туннелю после {max_attempts} попыток")
                logger.error(f"Полный вывод SSH: {output}")
                self.stop()
                raise RuntimeError("SSH tunnel is not responding")

    def stop(self):
        """Stop the SSH tunnel"""
        if self.pty:
            logger.info("🛑 Остановка SSH-туннеля...")
            try:
                self.pty.terminate()
                logger.info("✅ SSH процесс завершен")
            except Exception as e:
                logger.warning(f"⚠️ Ошибка при завершении SSH процесса: {e}")
            self.pty = None
            
            # На всякий случай убиваем все процессы ssh.exe
            logger.info("Завершение всех процессов ssh.exe...")
            try:
                result = subprocess.run(["taskkill", "/F", "/IM", "ssh.exe"], 
                                      capture_output=True, text=True)
                if result.returncode == 0:
                    logger.info("✅ Все процессы ssh.exe завершены")
                else:
                    logger.info(f"ℹ️ Процессы ssh.exe не найдены или уже завершены: {result.stderr}")
            except Exception as e:
                logger.warning(f"⚠️ Ошибка при завершении процессов ssh.exe: {e}")
            
            logger.info("🛑 SSH-туннель остановлен.")

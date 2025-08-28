# src/utils/ssh_tunnel.py
import subprocess
import time
import logging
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
                logging.error(f"Error reading from PTY: {e}")
                return None
        return None

    def start(self):
        """Запускает SSH-туннель."""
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
        """Stop the SSH tunnel"""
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

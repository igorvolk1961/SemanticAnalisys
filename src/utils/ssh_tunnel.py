# src/utils/ssh_tunnel.py
import logging
import subprocess
import time
import socket
import select
from winpty import PtyProcess
from typing import Optional

class SSHTunnel:
    """
    Управляет SSH-туннелем, запуская процесс ssh.exe через winpty.
    Это позволяет программно вводить пароль и управлять соединением.
    """
    def __init__(self, ssh_host: str, ssh_port: int, ssh_user: str, ssh_password: str, 
                 remote_port: int, local_port: int, timeouts: dict):
        self.ssh_host = ssh_host
        self.ssh_port = ssh_port
        self.ssh_user = ssh_user
        self.ssh_password = ssh_password
        self.remote_port = remote_port
        self.local_port = local_port
        self.timeouts = timeouts
        self.pty: Optional[PtyProcess] = None

    def _read_with_timeout(self, timeout: float = 0.5) -> Optional[str]:
        """Читает вывод из PTY с таймаутом, чтобы избежать блокировки."""
        if self.pty and self.pty.fd is not None:
            ready, _, _ = select.select([self.pty.fd], [], [], timeout)
            if ready:
                try:
                    return self.pty.read()
                except EOFError:
                    logging.warning("EOFError while reading from PTY, tunnel may have closed.")
                    return None
                except Exception as e:
                    logging.error(f"Error reading from PTY: {e}")
                    return None
        return None

    def start(self):
        """Запускает SSH-туннель."""
        logging.info(f"Starting SSH tunnel: localhost:{self.local_port} -> {self.ssh_host}:{self.remote_port}")
        cmd = [
            "ssh",
            "-v",  # Verbose mode for better logging
            "-o", "StrictHostKeyChecking=no",
            "-o", "PasswordAuthentication=yes",
            "-o", "PubkeyAuthentication=no",
            "-N",  # Do not execute a remote command
            "-L", f"{self.local_port}:localhost:{self.remote_port}",
            f"{self.ssh_user}@{self.ssh_host}",
            "-p", str(self.ssh_port)
        ]
        
        logging.info(f"SSH command: {' '.join(cmd)}")
        
        self.pty = PtyProcess.spawn(cmd)
        logging.info("SSH process started via PTY, waiting for password prompt...")
        
        self._handle_authentication()
        self._verify_connection()

    def _handle_authentication(self):
        """Обрабатывает процесс аутентификации, включая ввод пароля."""
        output = ""
        password_sent = False
        start_time = time.time()

        while time.time() - start_time < self.timeouts.get("pre_password_delay", 5):
            chunk = self._read_with_timeout()
            if chunk:
                output += chunk
                logging.debug(f"SSH_AUTH_OUTPUT: {chunk.strip()}")
                if "password:" in chunk.lower() and not password_sent:
                    logging.info("Password prompt detected, sending password...")
                    self.pty.write(f"{self.ssh_password}\\n")
                    password_sent = True
                    logging.info("Password sent.")
                    break
            time.sleep(0.1)

        if not password_sent:
            logging.warning("Password prompt not detected. Tunnel might use key-based auth or have failed.")

        # Ожидание подтверждения успешной аутентификации
        auth_success = False
        start_time = time.time()
        while time.time() - start_time < self.timeouts.get("post_password_delay", 10):
            chunk = self._read_with_timeout()
            if chunk:
                output += chunk
                logging.debug(f"SSH_POST_AUTH_OUTPUT: {chunk.strip()}")
                if "Authenticated to" in chunk or "Last login" in chunk or "Local forwarding listening on" in chunk:
                    auth_success = True
                    break
            time.sleep(0.1)
        
        if not auth_success:
            logging.error(f"SSH authentication may have failed. Full output:\\n{output}")
            self.stop()
            raise RuntimeError("SSH authentication failed or timed out.")
        logging.info("SSH authentication appears successful.")

    def _verify_connection(self):
        """Проверяет, что туннель действительно работает и порт прослушивается локально."""
        logging.info(f"Verifying tunnel connection on 127.0.0.1:{self.local_port}...")
        max_attempts = self.timeouts.get("max_attempts", 5)
        retry_delay = self.timeouts.get("retry_delay", 3)
        connection_timeout = self.timeouts.get("connection_timeout", 5)

        for attempt in range(max_attempts):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(connection_timeout)
                    sock.connect(('127.0.0.1', self.local_port))
                logging.info(f"SSH tunnel connection verified on port {self.local_port}.")
                return
            except Exception as e:
                logging.warning(f"Tunnel connection attempt {attempt + 1}/{max_attempts} failed: {e}")
                if attempt < max_attempts - 1:
                    time.sleep(retry_delay)
                else:
                    logging.error(f"Failed to connect to tunnel after {max_attempts} attempts.")
                    self.stop()
                    raise RuntimeError("SSH tunnel is not responding.")

    def stop(self):
        """Останавливает процесс SSH-туннеля."""
        if self.pty and self.pty.isalive():
            logging.info("Stopping SSH tunnel...")
            try:
                self.pty.terminate(force=True)
            except Exception as e:
                logging.error(f"Error terminating PTY process: {e}")
            
            # Дополнительно убиваем все процессы ssh.exe на случай, если PTY не справился
            try:
                subprocess.run(["taskkill", "/F", "/IM", "ssh.exe"], capture_output=True, check=False)
            except FileNotFoundError:
                # taskkill не доступен в не-Windows системах
                pass
            logging.info("SSH tunnel stopped.")
        self.pty = None 
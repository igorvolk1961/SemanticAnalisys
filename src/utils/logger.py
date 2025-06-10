from loguru import logger
import sys
import os
from core.config.app_config import LoggingConfig


def setup_logging(config: LoggingConfig):
    logger.remove()  # Удаляем стандартный handler

    # Формат с поддержкой Unicode
    log_format = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | " \
                "<level>{level: <8}</level> | " \
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - " \
                "<level>{message}</level>"

    if config.file:
        # Очищаем старый лог-файл если он существует
        if os.path.exists(config.file):
            try:
                os.remove(config.file)
                logger.info(f"Removed old log file: {config.file}")
            except Exception as e:
                logger.warning(f"Failed to remove old log file {config.file}: {e}")
        
        # Создаем директорию для лога если её нет
        log_dir = os.path.dirname(config.file)
        if log_dir and not os.path.exists(log_dir):
            try:
                os.makedirs(log_dir)
                logger.info(f"Created log directory: {log_dir}")
            except Exception as e:
                logger.warning(f"Failed to create log directory {log_dir}: {e}")

        logger.add(
            config.file,
            level=config.level,
            format=log_format,
            rotation="10 MB",
            retention="30 days",
            encoding="utf-8",  # Явно указываем кодировку UTF-8
            enqueue=True,  # Добавляем очередь для потокобезопасности
            backtrace=True,
            diagnose=True
        )

    logger.add(
        sys.stderr,
        level=config.level,
        format=log_format,
        colorize=True
    )
    
    logger.info("Logging setup completed")
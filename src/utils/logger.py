from loguru import logger
import sys
from core.config.app_config import LoggingConfig


def setup_logging(config: LoggingConfig):
    logger.remove()  # Удаляем стандартный handler

    # Формат с поддержкой Unicode
    log_format = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | " \
                "<level>{level: <8}</level> | " \
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - " \
                "<level>{message}</level>"

    if config.file:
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
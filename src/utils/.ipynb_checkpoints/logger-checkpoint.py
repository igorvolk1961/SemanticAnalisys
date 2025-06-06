from loguru import logger
from pathlib import Path
from ..config.app_config import LoggingConfig


def setup_logging(config: LoggingConfig):
    logger.remove()  # Удаляем стандартный handler

    if config.file:
        logger.add(
            config.file,
            level=config.level,
            rotation="10 MB",
            retention="30 days"
        )

    logger.add(
        sys.stderr,
        level=config.level,
        format="<green>{time}</green> <level>{message}</level>"
    )
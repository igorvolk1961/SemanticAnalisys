"""
Модуль для загрузки и управления конфигурацией
"""

import os
import yaml
from typing import Dict, Any
from pathlib import Path
from loguru import logger

import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent))

from models import BackendConfig, CacheConfig, PipelineConfig


class ConfigManager:
    """Менеджер конфигурации"""
    
    def __init__(self, config_path: str = None):
        if config_path is None:
            # Используем абсолютный путь относительно текущего файла
            current_file = Path(__file__)
            self.config_path = current_file.parent.parent / "config" / "config.yaml"
        else:
            self.config_path = Path(config_path)
        
        logger.debug(f"Путь к конфигурационному файлу: {self.config_path.absolute()}")
        self._config = None
        self._load_config()
    
    def _load_config(self):
        """Загрузка конфигурации из файла"""
        try:
            if not self.config_path.exists():
                logger.warning(f"Конфигурационный файл {self.config_path} не найден. Используются значения по умолчанию.")
                self._config = self._get_default_config()
                return
            
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)
                
            logger.debug(f"Конфигурация загружена из {self.config_path}")
            
        except Exception as e:
            logger.error(f"Ошибка загрузки конфигурации: {e}")
            self._config = self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Возвращает конфигурацию по умолчанию"""
        return {
            "api": {
                "host": "0.0.0.0",
                "port": 8000,
                "debug": True
            },
            "cache": {
                "enabled": True,
                "redis_host": "localhost",
                "redis_port": 6379,
                "redis_db": 0,
                "ttl": 3600
            },
            "backends": {
                "type": "ollama",
                "vllm": {
                    "base_url": "http://localhost:8000",
                    "timeout": 300,
                    "max_retries": 3
                },
                "ollama": {
                    "base_url": "http://localhost:11434",
                    "model": "llama2",
                    "timeout": 300
                },
                "llamacpp": {
                    "model_path": "./models/llama-2-7b.gguf",
                    "n_ctx": 2048,
                    "n_threads": 4
                }
            },
            "pipeline": {
                "stages": {
                    "cache_check": True,
                    "structure_extraction": True,
                    "topic_fragmentation": True,
                    "structure_enrichment": True
                },
                "batch_size": 10,
                "max_workers": 4,
                "timeout": 300
            },
            "logging": {
                "level": "INFO",
                "format": "{time} | {level} | {name}:{function}:{line} | {message}",
                "file": "logs/pipeline.log"
            },
            "document": {
                "supported_formats": ["txt", "pdf", "doc", "docx"],
                "max_file_size": 50,
                "encodings": ["utf-8", "cp1251", "windows-1251"]
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """Получение значения конфигурации по ключу"""
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_config(self) -> Dict[str, Any]:
        """Получение всей конфигурации"""
        return self._config
    
    def get_backend_config(self) -> BackendConfig:
        """Получение конфигурации бэкенда"""
        backend_type = self.get("backends.type", "ollama")
        backend_config = self.get(f"backends.{backend_type}", {})
        
        return BackendConfig(
            type=backend_type,
            **backend_config
        )
    
    def get_cache_config(self) -> CacheConfig:
        """Получение конфигурации кэша"""
        cache_config = self.get("cache", {})
        return CacheConfig(**cache_config)
    
    def get_pipeline_config(self) -> PipelineConfig:
        """Получение конфигурации пайплайна"""
        pipeline_config = self._config.get("pipeline", {})
        return PipelineConfig(**pipeline_config)
    
    def get_rule_based_roles_config(self) -> Dict[str, Any]:
        """Получение конфигурации правил ролей"""
        return self._config.get("rule_based_roles", {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Получение конфигурации логирования"""
        return self._config.get("logging", {})
    
    def get_api_config(self) -> Dict[str, Any]:
        """Получение конфигурации API"""
        return self._config.get("api", {})
    
    def get_document_config(self) -> Dict[str, Any]:
        """Получение конфигурации обработки документов"""
        return self.get("document", {})
    
    def get_manual_mode_config(self) -> Dict[str, Any]:
        """Получение конфигурации ручного режима запуска"""
        return self.get("manual_mode", {})
    
    def is_stage_enabled(self, stage_name: str) -> bool:
        """Проверка, включен ли этап обработки"""
        stages = self.get("pipeline.stages", {})
        return stages.get(stage_name, False)
    
    def reload(self):
        """Перезагрузка конфигурации"""
        logger.info("Перезагрузка конфигурации...")
        self._load_config()


# Глобальный экземпляр конфигурации
config = ConfigManager()

# Настройка логирования из конфигурации
import sys
import os
from loguru import logger

# Удаляем стандартный обработчик
logger.remove()

# Получаем настройки логирования из конфигурации
logging_config = config.get_logging_config()

# Определяем окружение
is_production = os.getenv("ENVIRONMENT", "development").lower() == "production"
is_development = not is_production

# Добавляем логирование в консоль
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>\n{exception}",
    level=logging_config.get("level", "INFO"),
    backtrace=True,  # Включаем traceback
    diagnose=True    # Включаем диагностику
)

# Добавляем логирование в файл из конфигурации
log_file = logging_config.get("file", "logs/pipeline.log")

if is_production:
    # Продакшн: ротация и сохранение логов
    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function} - {message}\n{exception}",
        level=logging_config.get("level", "INFO"),
        rotation="100 MB",  # Ротация каждые 100 MB
        retention="30 days",  # Хранить 30 дней
        compression="zip",  # Сжимать старые логи
        backtrace=True,  # Включаем traceback
        diagnose=True    # Включаем диагностику
    )
else:
    # Разработка: очистка при каждом запуске
    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function} - {message}\n{exception}",
        level=logging_config.get("level", "DEBUG"),
        mode="w",  # Режим записи - перезаписывает файл при каждом запуске
        backtrace=True,  # Включаем traceback
        diagnose=True    # Включаем диагностику
    )

# Добавляем логирование ошибок в отдельный файл
error_log_file = log_file.replace(".log", "_errors.log")

if is_production:
    # Продакшн: ротация и сохранение ошибок
    logger.add(
        error_log_file,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function} - {message}\n{exception}",
        level="ERROR",
        rotation="50 MB",  # Ротация каждые 50 MB
        retention="90 days",  # Хранить ошибки 90 дней
        compression="zip",  # Сжимать старые логи
        backtrace=True,  # Включаем traceback
        diagnose=True    # Включаем диагностику
    )
else:
    # Разработка: очистка при каждом запуске
    logger.add(
        error_log_file,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function} - {message}\n{exception}",
        level="ERROR",
        mode="w",  # Режим записи - перезаписывает файл при каждом запуске
        backtrace=True,  # Включаем traceback
        diagnose=True    # Включаем диагностику
    ) 

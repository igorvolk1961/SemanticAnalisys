from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict
import yaml
from pathlib import Path
import os
import json5


def find_project_root(marker: str = 'pyproject.toml') -> Path:
    """Находит корневую папку проекта по наличию маркерного файла"""
    current = Path.cwd()
    while current != current.parent:
        if (current / marker).exists():
            return current
        current = current.parent
    return Path.cwd()  # fallback

# core/config/app_config.py
class ExtractionConfig(BaseModel):
    content_path: List[str] = Field(..., description="Path to content field")
    remove_paths: List[str] = Field(default_factory=list,
                                  description="Paths to fields that should be removed")

class ValidationErrorWeights(BaseModel):
    schema_weight: int = Field(3, ge=1)
    required_fields: int = Field(2, ge=1)
    semantic: int = Field(1, ge=1)
    format: int = Field(1, ge=1)

class PathsConfig(BaseModel):
    input: Path = Field(..., description="Input JSON5 document path")
    output: Path = Field(..., description="Output JSON5 document path")
    prompt: Path = Field(..., description="Path to prompt template")
    examples: Path = Field(..., description="Path to examples config")
    validation_prompt: Optional[Path] = Field(None, description="Path to validation prompt template")


class ProcessingConfig(BaseModel):
    backend_config: Path = Field(..., description="Backend config path")
    validation: Optional[Dict] = Field(None, description="Validation configuration")


class LoggingConfig(BaseModel):
    level: str = Field("INFO")

    @field_validator('level')
    def validate_level(cls, v):
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError('Must be one of: DEBUG, INFO, WARNING, ERROR')
        return v

    file: Optional[Path] = None


class ValidationConfig(BaseModel):
    prompt_path: Optional[Path] = Field(None, description="Path to validation prompt template")
    max_retries: int = Field(1, ge=1, description="Maximum number of validation retries")
    strict: bool = Field(False, description="Whether to strictly enforce validation")


class AppConfig(BaseModel):
    paths: PathsConfig
    processing: ProcessingConfig
    logging: LoggingConfig
    extraction: ExtractionConfig
    validation: Optional[ValidationConfig] = None

    @classmethod
    def from_yaml(cls, config_path: str) -> 'AppConfig':
        """
        Загружает конфигурацию из YAML-файла, разрешая пути относительно корня проекта

        Args:
            config_path: Путь к YAML-файлу конфигурации (относительно рабочей директории)

        Returns:
            Экземпляр AppConfig с загруженными данными

        Raises:
            FileNotFoundError: Если файл конфигурации не существует
            ValueError: Если данные конфигурации невалидны
        """
        # Определяем корень проекта
        project_root = find_project_root()

        # Проверка существования файла конфигурации
        config_file = project_root / config_path
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_file}")

        # Загрузка и валидация YAML
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)

            # Функция для разрешения путей относительно корня проекта
            def resolve_path(path):
                p = Path(path)
                return (project_root / p).resolve() if not p.is_absolute() else p

            # Обрабатываем пути
            if 'paths' in config_data:
                for path_field in ['input', 'output', 'prompt', 'examples', 'validation_prompt']:
                    if path_field in config_data['paths']:
                        config_data['paths'][path_field] = resolve_path(config_data['paths'][path_field])

            if 'logging' in config_data and 'file' in config_data['logging'] and config_data['logging']['file']:
                config_data['logging']['file'] = resolve_path(config_data['logging']['file'])

            # Обрабатываем путь к валидационному промпту
            if 'validation' in config_data and 'prompt_path' in config_data['validation']:
                config_data['validation']['prompt_path'] = resolve_path(config_data['validation']['prompt_path'])

            return cls(**config_data)

        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in config file: {e}")
        except Exception as e:
            raise ValueError(f"Error loading config: {e}")
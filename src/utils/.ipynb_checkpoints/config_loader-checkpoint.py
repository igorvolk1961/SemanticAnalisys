from pathlib import Path
import yaml
import sys
from typing import Dict, Any

from core.config.app_config import AppConfig
from core.config.model_config import ModelConfig

class ConfigLoader:
    @staticmethod
    def load_app_config(path: Path) -> AppConfig:
        with open(path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        return AppConfig(**config_data)

    @staticmethod
    def load_model_config(path: Path) -> ModelConfig:
        with open(path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        return ModelConfig(**config_data)

    @classmethod
    def load_all(cls, app_config_path: str, model_config_path: str) -> Dict[str, Any]:
        app_config = cls.load_app_config(Path(app_config_path))
        model_config = cls.load_model_config(Path(model_config_path))
        return {
            "app": app_config.dict(),
            "model": model_config.dict()
        }
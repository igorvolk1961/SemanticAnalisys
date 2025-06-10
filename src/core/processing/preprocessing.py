# core/processing/preprocessing.py
from typing import Any, Dict
from pathlib import Path
import json5
from core.config.app_config import AppConfig


def load_and_preprocess_document(config: AppConfig) -> Dict[str, Any]:
    """Загружает документ и выполняет предобработку"""
    with open(config.paths.input, 'r', encoding='utf-8') as f:
        document = json5.load(f)
    return document
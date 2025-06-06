# core/processing/postprocessing.py
from typing import Dict, Any, List
from pathlib import Path
import json5
from core.config.app_config import AppConfig


def save_processed_document(document: Dict[str, Any], fragments: List[Dict[str, Any]],
                          results: List[Any], config: AppConfig) -> None:
    """Сохраняет обработанный документ с результатами"""
    # Обновляем документ с результатами
    for frag, result in zip(fragments, results):
        frag["data"] = result

    # Сохранение результатов
    with open(config.paths.output, 'w', encoding='utf-8') as f:
        json5.dump(document, f, indent=2, ensure_ascii=False)
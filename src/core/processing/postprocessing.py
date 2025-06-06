# core/processing/postprocessing.py
from typing import Dict, Any, List
from pathlib import Path
import json5
from core.config.app_config import AppConfig
#import aiofiles


async def save_processed_document(document: Dict[str, Any], fragments: List[Dict[str, Any]],
                          results: List[Any], config: AppConfig) -> None:
    """Сохраняет обработанный документ с результатами"""
    # Обновляем документ с результатами
    for frag, result in zip(fragments, results):
        frag["data"] = result

    # Сохранение результатов
#    async with aiofiles.open(config.paths.output, 'w', encoding='utf-8') as f:
    with open(config.paths.output, 'w', encoding='utf-8') as f:
        f.write(json5.dumps(document, indent=2, ensure_ascii=False))
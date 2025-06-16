# core/processing/postprocessing.py
from typing import Dict, Any, List, Union
from pathlib import Path
import json5
from core.config.app_config import AppConfig
#import aiofiles


def remove_fields(data: Dict[str, Any], paths: List[str]) -> Dict[str, Any]:
    """Удаляет указанные пути из данных"""
    for path in paths:
        _remove_by_path(data, path)
    return data


def _remove_by_path(data: Union[Dict, List], path: str) -> bool:
    """Рекурсивно удаляет поле по указанному пути"""
    if not path:
        return False

    # Разбиваем путь на части
    parts = []
    for part in path.split('.'):
        if part.endswith('[]'):
            parts.append((part[:-2], True))  # (key, is_array)
        else:
            parts.append((part, False))

    return _remove_field_recursive(data, parts)


def _remove_field_recursive(data: Any, parts: List[tuple]) -> bool:
    """Рекурсивная функция для удаления поля"""
    if not parts:
        return False

    current_key, is_array = parts[0]

    if isinstance(data, dict):
        if current_key not in data:
            return False

        if len(parts) == 1:
            # Это последняя часть пути - удаляем поле
            data.pop(current_key)
            return True

        # Продолжаем рекурсию
        if is_array and isinstance(data[current_key], list):
            changed = False
            for item in data[current_key]:
                if _remove_field_recursive(item, parts[1:]):
                    changed = True
            return changed
        else:
            return _remove_field_recursive(data[current_key], parts[1:])

    elif isinstance(data, list):
        changed = False
        for item in data:
            if _remove_field_recursive(item, parts):
                changed = True
        return changed

    return False


async def save_processed_document(document: Dict[str, Any], fragments: List[Dict[str, Any]],
                          results: List[Any], config: AppConfig, stats: Dict[str, Any] = None) -> None:
    """Сохраняет обработанный документ с результатами"""
    # Обновляем документ с результатами
    for frag, result in zip(fragments, results):
        frag["data"] = result

    # Удаляем ненужные поля после обработки
    if hasattr(config.extraction, 'remove_paths') and config.extraction.remove_paths:
        document = remove_fields(document, config.extraction.remove_paths)

    # Добавляем статистику, если она предоставлена
    if stats:
        document["statistics"] = {
            "max_input_tokens": stats.get("max_input_tokens", 0),
            "max_output_tokens": stats.get("max_output_tokens", 0),
            "max_total_tokens": stats.get("max_total_tokens", 0)
        }


    # Сохранение результатов
#    async with aiofiles.open(config.paths.output, 'w', encoding='utf-8') as f:
    with open(config.paths.output, 'w', encoding='utf-8') as f:
        f.write(json5.dumps(document, indent=2, ensure_ascii=False))
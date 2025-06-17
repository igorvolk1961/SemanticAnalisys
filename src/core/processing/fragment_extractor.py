# core/processing/fragment_extractor.py
from typing import Dict, Any, List, Generator
from core.config.app_config import AppConfig


def extract_fragments(document: Dict[str, Any], config: AppConfig) -> List[Dict[str, Any]]:
    """Извлекает фрагменты текста из документа по указанным в конфигурации путям"""
    fragments = []

    # Извлекаем content
    for path in config.extraction.content_path:
        parts = path.split('.')
        for content in _get_nested_containers(document, parts):
            fragments.append(content)

    return fragments[:1] if fragments else []


def _get_nested_containers(obj: Any, parts: List[str]) -> Generator[Any, None, None]:
    """Рекурсивно получает контейнеры, содержащие последний элемент пути"""
    if not parts:
        return
    
    current_part = parts[0]
    remaining_parts = parts[1:]
    
    if not remaining_parts:
        # Это последняя часть - возвращаем контейнер, который должен содержать этот ключ
        if '[]' in current_part:
            key = current_part.replace('[]', '')
            if key in obj and isinstance(obj[key], list):
                yield obj
        elif '[' in current_part and ']' in current_part:
            key = current_part.split('[')[0]
            if key in obj and isinstance(obj[key], list):
                yield obj
        else:
            if current_part in obj and len(obj[current_part]) > 0:
                yield obj
        return
    
    # Обработка промежуточных частей пути
    if '[]' in current_part:
        key = current_part.replace('[]', '')
        if key in obj and isinstance(obj[key], list):
            for item in obj[key]:
                yield from _get_nested_containers(item, remaining_parts)
    elif '[' in current_part and ']' in current_part:
        key = current_part.split('[')[0]
        index = int(current_part.split('[')[1].split(']')[0])
        if key in obj and isinstance(obj[key], list) and len(obj[key]) > index:
            yield from _get_nested_containers(obj[key][index], remaining_parts)
    else:
        if current_part in obj:
            yield from _get_nested_containers(obj[current_part], remaining_parts)
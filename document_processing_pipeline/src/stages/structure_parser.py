"""
Модуль парсинга структуры документов
"""

import re
import json
from typing import Dict, Any, List
from loguru import logger


def parse_document_to_dict(text: str) -> Dict[str, Any]:
    """
    Парсит структурированный документ и возвращает словарь с иерархической структурой
    
    Args:
        text (str): Исходный текст документа
        
    Returns:
        Dict: Словарь с иерархической структурой
    """
    try:
        # Проверяем входные данные
        if not text or not isinstance(text, str):
            raise ValueError("Текст документа не может быть пустым")
        
        # Очищаем и разбиваем на строки
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        if not lines:
            logger.warning("Документ не содержит непустых строк")
            return {'sections': []}
        
        logger.info(f"Начинаю парсинг документа: {len(lines)} строк")
        
        sections = []
        stack = []
        
        for line_num, line in enumerate(lines, 1):
            try:
                level = None
                section_data = None
                
                # 1. Основные разделы (1., A., Раздел 1.) - обязательная точка в конце
                if re.match(r'^(?:Раздел\s*)?(\d+|[A-ZА-Я]|[IVXLCDM]+)\.(\s|$|[^\d)])', line):
                    match = re.match(r'^((?:Раздел\s*)?(\d+|[A-ZА-Я]|[IVXLCDM]+))\.(\s*)(.*)', line)
                    if not match:
                        match = re.match(r'^((?:Раздел\s*)?(\d+|[A-ZА-Я]|[IVXLCDM]+))\.(.*)', line)
                    
                    if match:
                        level = 1
                        num = match.group(1) + '.'
                        title = match.group(4).strip() if match.group(4) else match.group(3).strip() if match.group(3) else ''
                        section_data = {
                            'section_number': num,
                            'section_title': title,
                            'content': '',
                            'subsection': []
                        }
                        logger.debug(f"Строка {line_num}: Основной раздел {num} - {title}")
                
                # 2. Цифровые подразделы (1.1, 1.1., 1.1.1, 1.1.1.1)
                elif re.match(r'^\d+(\.\d+)+[.)]?(\s|$|[^\d)])', line):
                    match = re.match(r'^(\d+(?:\.\d+)+)([.)])?(\s*)(.*)', line)
                    if not match:
                        match = re.match(r'^(\d+(?:\.\d+)+)([.)])?(.*)', line)
                    
                    if match:
                        level = match.group(1).count('.') + 1
                        num = match.group(1) + (match.group(2) if match.group(2) else '')
                        title = match.group(4).strip() if match.group(4) else match.group(3).strip() if match.group(3) else ''
                        
                        # Проверяем корректность уровня
                        if level > 1:
                            section_data = {
                                'section_number': num,
                                'section_title': title,
                                'content': '',
                                'subsection': []
                            }
                            logger.debug(f"Строка {line_num}: Цифровой подраздел {num} (уровень {level}) - {title}")
                
                # 3. Буквенные подразделы (A.1, A.1., A.1.1)
                elif re.match(r'^[A-ZА-Я]\.\d+(\.\d+)*[.)]?(\s|$|[^\d)])', line):
                    match = re.match(r'^([A-ZА-Я](?:\.\d+)+)([.)])?(\s*)(.*)', line)
                    if not match:
                        match = re.match(r'^([A-ZА-Я](?:\.\d+)+)([.)])?(.*)', line)
                    
                    if match:
                        level = match.group(1).count('.') + 1
                        num = match.group(1) + (match.group(2) if match.group(2) else '')
                        title = match.group(4).strip() if match.group(4) else match.group(3).strip() if match.group(3) else ''
                        
                        # Проверяем корректность уровня
                        if level > 1:
                            section_data = {
                                'section_number': num,
                                'section_title': title,
                                'content': '',
                                'subsection': []
                            }
                            logger.debug(f"Строка {line_num}: Буквенный подраздел {num} (уровень {level}) - {title}")
                
                # 4. Скобочная нумерация (a), б), 1), 2) - ТОЛЬКО на верхнем уровне
                elif re.match(r'^([a-zа-я]|\d+)\)(\s|$)', line) and not stack:
                    # Скобочная нумерация только если нет родительских разделов (уровень 1)
                    match = re.match(r'^([a-zа-я]|\d+)\)(\s*)(.*)', line)
                    
                    if match:
                        level = 1
                        num = match.group(1) + ')'
                        title = match.group(3).strip() if match.group(3) else ''
                        
                        section_data = {
                            'section_number': num,
                            'section_title': title,
                            'content': '',
                            'subsection': []
                        }
                        logger.debug(f"Строка {line_num}: Скобочная нумерация верхнего уровня {num} - {title}")
                
                if section_data:
                    # Удаляем более высокие уровни из стека
                    while stack and stack[-1]['level'] >= level:
                        stack.pop()
                    
                    # Добавляем в иерархию
                    if stack:
                        stack[-1]['section']['subsection'].append(section_data)
                        logger.debug(f"Добавлен подраздел {num} к разделу {stack[-1]['section']['section_number']}")
                    else:
                        sections.append(section_data)
                        logger.debug(f"Добавлен основной раздел {num}")
                    
                    stack.append({'level': level, 'section': section_data})
                else:
                    # Добавляем текст к текущему разделу
                    if stack:
                        if stack[-1]['section']['content']:
                            stack[-1]['section']['content'] += '\n' + line
                        else:
                            stack[-1]['section']['content'] = line
                        logger.debug(f"Добавлен текст к разделу {stack[-1]['section']['section_number']}")
                    else:
                        # Если нет разделов, создаем корневой раздел
                        if not sections:
                            sections.append({
                                'section_number': '0',
                                'section_title': '',
                                'content': line,
                                'subsection': []
                            })
                            logger.debug("Создан корневой раздел для метаданных без заголовка")
                        else:
                            # Добавляем к первому разделу
                            if sections[0]['content']:
                                sections[0]['content'] += '\n' + line
                            else:
                                sections[0]['content'] = line
                            logger.debug("Добавлен текст к корневому разделу")
                            
            except Exception as e:
                logger.warning(f"Ошибка обработки строки {line_num}: {e}")
                continue
        
        # Очищаем пустые разделы
        sections = _cleanup_empty_sections(sections)
        
        result = {'sections': sections}
        logger.info(f"Парсинг завершен: {len(sections)} основных разделов")
        
        return result
        
    except Exception as e:
        logger.error(f"Критическая ошибка парсинга документа: {e}")
        # Возвращаем базовую структуру в случае ошибки
        return {
            'sections': [{
                'section_number': '0',
                'section_title': '',
                'content': f'Ошибка: {str(e)}',
                'subsection': []
            }]
        }


def _cleanup_empty_sections(sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Удаляет пустые разделы и подразделы
    
    Args:
        sections: Список разделов
        
    Returns:
        Очищенный список разделов
    """
    cleaned_sections = []
    
    for section in sections:
        # Рекурсивно очищаем подразделы
        if section.get('subsection'):
            section['subsection'] = _cleanup_empty_sections(section['subsection'])
        
        # Проверяем, есть ли контент или подразделы
        has_content = bool(section.get('content', '').strip())
        has_subsections = bool(section.get('subsection'))
        
        if has_content or has_subsections:
            cleaned_sections.append(section)
    
    return cleaned_sections


def parse_document_to_json(text: str) -> str:
    """
    Парсит документ и возвращает JSON строку
    
    Args:
        text (str): Исходный текст документа
        
    Returns:
        str: JSON строка с иерархической структурой
    """
    try:
        result = parse_document_to_dict(text)
        return json.dumps(result, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Ошибка преобразования в JSON: {e}")
        return json.dumps({
            'sections': [{
                'section_number': '0',
                'section_title': '',
                'content': f'Ошибка: {str(e)}',
                'subsection': []
            }]
        }, indent=2, ensure_ascii=False) 
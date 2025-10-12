"""
Модуль парсинга структуры документов с использованием SpaCy
"""

import re
import json
from typing import Dict, Any, List, Tuple
from loguru import logger

try:
    import spacy
    SPACY_AVAILABLE = True
    logger.info("SpaCy импортирован успешно")
    
    # Загружаем русскую модель SpaCy
    try:
        nlp = spacy.load("ru_core_news_sm")
        logger.info("Загружена русская модель SpaCy: ru_core_news_sm")
    except OSError as e:
        logger.warning(f"Ошибка загрузки русской модели: {e}")
        try:
            # Если русская модель недоступна, используем английскую
            nlp = spacy.load("en_core_web_sm")
            logger.info("Загружена английская модель SpaCy: en_core_web_sm")
        except OSError as e2:
            logger.error(f"Ошибка загрузки английской модели: {e2}")
            SPACY_AVAILABLE = False
            nlp = None
except ImportError as e:
    SPACY_AVAILABLE = False
    nlp = None
    logger.error(f"SpaCy не импортирован: {e}")

logger.info(f"Итоговый статус: SPACY_AVAILABLE = {SPACY_AVAILABLE}")
if nlp:
    logger.info(f"Модель загружена: {nlp.meta.get('name', 'unknown')}")
else:
    logger.warning("Модель SpaCy не загружена (nlp = None)")


def parse_document_to_dict(text: str) -> Dict[str, Any]:
    """
    Парсит структурированный документ с контекстной логикой определения элементов:
    
    ОСНОВНАЯ ЛОГИКА:
    1. Детекция метаданных (до первого маркера нумерации) - собираются в zero_section_content
    2. Переход в основной текст (по первому найденному глаголу) - удаляются разделы оглавления
    3. Контекстное определение разделов/списков на основе текущего состояния
    
    КЛЮЧЕВЫЕ ТОНКОСТИ:
    - Разделы vs элементы списков: определяется функцией _is_section_not_list()
      * Элемент списка: номер=1 ИЛИ уже в активном списке (current_list не None)
      * Раздел: все остальные случаи
    
    - Последовательность разделов: если номер>1 и глаголы не найдены - это метаданные
    
    - Иерархия: разделы (1., 2., 3.) -> подразделы (1.1., 2.1.) -> подподразделы (1.1.1., 2.1.1.)
    
    - Завершение списков: _finalize_list() вызывается при создании новых разделов/подразделов/подподразделов
    
    - Метаданные: строки до первого нумерованного раздела собираются в нулевой раздел
    
    Args:
        text (str): Исходный текст документа
        
    Returns:
        Dict: Словарь с иерархической структурой {'sections': [...]}
    """
    try:
        logger.info(f"Начинаю парсинг документа с новой логикой")
        logger.debug(f"Длина текста: {len(text)} символов")
        
        # Проверяем входные данные
        if not text or not isinstance(text, str):
            raise ValueError("Текст документа не может быть пустым")
        
        logger.debug(f"Статус SpaCy: {SPACY_AVAILABLE}")
        
        if not SPACY_AVAILABLE:
            logger.warning("SpaCy недоступен, используется fallback режим")
            return _fallback_parse(text)
        
        logger.info("SpaCy доступен, начинаю парсинг")
        
        # 1. Делим на параграфы
        paragraphs = _split_into_paragraphs(text)
        logger.info(f"Разделено на {len(paragraphs)} параграфов")
        
        # 2. Строим структуру документа по новой логике
        logger.debug("Строю структуру документа по новой логике...")
        sections = _build_document_structure_new_logic(paragraphs)
        
        result = {'sections': sections}
        logger.info(f"Парсинг завершен: {len(sections)} основных разделов")
        
        return result
        
    except Exception as e:
        logger.error(f"Критическая ошибка парсинга документа: {e}")
        return _fallback_parse(text)


def _split_into_paragraphs(text: str) -> List[str]:
    """
    Делит текст на параграфы (разделитель: один перенос строки)
    
    Args:
        text (str): Исходный текст
        
    Returns:
        List[str]: Список параграфов
    """
    # Разбиваем по переносам строк
    raw_lines = text.split('\n')
    logger.debug(f"Сырых строк: {len(raw_lines)}")
    
    # Убираем пустые и показываем детали
    paragraphs = []
    for i, line in enumerate(raw_lines):
        stripped = line.strip()
        if stripped:
            paragraphs.append(stripped)
            logger.debug(f"Параграф {len(paragraphs)-1}: '{stripped[:50]}...'")
        else:
            logger.debug(f"Пустая строка {i}: '{line}'")
    
    logger.debug(f"Итого параграфов: {len(paragraphs)}")
    return paragraphs








def _has_section_numbering_pattern(text: str) -> bool:
    """
    Проверяет, соответствует ли строка паттерну нумерации разделов
    (НЕ определяет контекст - раздел это или список)
    
    Args:
        text: Текст для проверки
        
    Returns:
        bool: True если соответствует паттерну нумерации
    """
    # Паттерны нумерации (без требования заглавной буквы):
    # - "1", "1.", "2", "2." и т.д. + любой текст
    # - "Раздел 1", "Раздел 1.", "Глава 1", "Глава 1." и т.д.
    # - "Часть 1", "Часть 1.", "Параграф 1", "Параграф 1." и т.д.
    
    patterns = [
        r'^\d+\.?\s+\S',  # "1. Введение", "2 основная", "3. иванов" - любой непробельный символ
        r'^Раздел\s+\d+\.?\s+\S',  # "Раздел 1. Название"
        r'^Глава\s+\d+\.?\s+\S',   # "Глава 1. Название"
        r'^Часть\s+\d+\.?\s+\S',   # "Часть 1. Название"
        r'^Параграф\s+\d+\.?\s+\S' # "Параграф 1. Название"
    ]
    
    for pattern in patterns:
        if re.match(pattern, text):
            return True
    
    return False


def _is_numbered_list_item(text: str) -> bool:
    """
    Проверяет, является ли строка элементом нумерованного списка
    
    Args:
        text: Текст для проверки
        
    Returns:
        bool: True если это элемент списка
    """
    # Элемент списка: номер с точкой в конце (1., 2., 3.) или без точки (1, 2, 3)
    # НО НЕ номер с точкой в середине (1.1., 2.1.)
    return bool(
        re.match(r'^\d+\.?\s+', text) and 
        not re.match(r'^\d+\.\d+', text)
    )


def _extract_number_from_text(text: str) -> int:
    """
    Извлекает номер из текста
    
    Args:
        text: Текст (например, "1. Название", "2 Название", "Раздел 1. Название")
        
    Returns:
        int: Номер или 0 если не найден
    """
    # Сначала пробуем номер в начале строки
    match = re.match(r'^(\d+)', text)
    if match:
        return int(match.group(1))
    
    # Затем пробуем именованные разделы
    match = re.match(r'^(Раздел|Глава|Часть|Параграф)\s+(\d+)', text)
    if match:
        return int(match.group(2))
    
    return 0

def _get_numbering_level(text: str) -> int:
    """
    Определяет уровень нумерации (1 = раздел, 2 = подраздел, 3 = подподраздел)
    """
    # Подсчитываем количество точек в начале
    match = re.match(r'^(\d+(?:\.\d+)*)', text)
    if match:
        numbering = match.group(1)
        return len(numbering.split('.'))
    return 0

def _is_subsection_marker(text: str) -> bool:
    """
    Проверяет, является ли текст маркером подраздела (например, 1.1., 2.1.)
    """
    return bool(re.match(r'^\d+\.\d+\.?\s+\S', text))

def _is_subsubsection_marker(text: str) -> bool:
    """
    Проверяет, является ли текст маркером подподраздела (например, 1.1.1., 2.1.1.)
    """
    return bool(re.match(r'^\d+\.\d+\.\d+\.?\s*(\S.*)?$', text))

def _extract_full_numbering(text: str) -> str:
    """
    Извлекает полную нумерацию (например, "1.1", "2.1.3")
    """
    match = re.match(r'^(\d+(?:\.\d+)*)', text)
    if match:
        return match.group(1)
    return ""


def _is_section_not_list(text: str, found_verbs: bool, current_section: dict, current_subsection: dict, current_subsubsection: dict = None, current_list: dict = None) -> bool:
    """
    КЛЮЧЕВАЯ ФУНКЦИЯ: Определяет, является ли нумерованный текст разделом или элементом списка.
    
    КРИТИЧЕСКАЯ ЛОГИКА:
    - Если мы уже внутри раздела И найдены глаголы:
      * Элемент списка: номер=1 (начало нового списка) ИЛИ уже в активном списке
      * Раздел: все остальные случаи
    
    ПРИМЕРЫ:
    - "1. Проверка кэша" (номер=1, в разделе) -> элемент списка (False)
    - "2. Извлечение структуры" (номер=2, в списке) -> элемент списка (False) 
    - "3. Заключение" (номер=3, не в списке) -> раздел (True)
    
    Args:
        text: Текст для анализа
        found_verbs: Найдены ли глаголы в документе (т.е. начался ли основной текст)
        current_section: Текущий раздел (None если нет)
        current_subsection: Текущий подраздел (None если нет)
        current_subsubsection: Текущий подподраздел (None если нет)
        current_list: Текущий нумерованный список (None если нет)
        
    Returns:
        bool: True если это раздел, False если это элемент списка
    """
    # Если это именованный раздел (Раздел 1, Глава 1 и т.д.) - всегда раздел
    if re.match(r'^(Раздел|Глава|Часть|Параграф)\s+\d+', text):
        return True
    
    # Если это подраздел (1.1.) или подподраздел (1.1.1.) - всегда раздел
    if _is_subsection_marker(text) or _is_subsubsection_marker(text):
        return True
    
    # Если глаголы еще не найдены (мы в метаданных/оглавлении) - вероятно раздел
    if not found_verbs:
        return True
    
    # Если мы уже внутри раздела, подраздела или подподраздела И найдены глаголы
    if (current_section or current_subsection or current_subsubsection) and found_verbs:
        text_number = _extract_number_from_text(text)
        
        # Это элемент списка только если:
        # 1. Номер равен 1 (начало нового списка)
        # 2. ИЛИ мы уже в нумерованном списке (current_list не None)
        if text_number == 1 or current_list is not None:
            return False
    
    # В остальных случаях - раздел
    return True


def _build_document_structure_new_logic(paragraphs: List[str]) -> List[Dict[str, Any]]:
    """
    Строит структуру документа по новой логике с поддержкой иерархии
    
    Args:
        paragraphs: Список параграфов
        
    Returns:
        List[Dict]: Структура документа
    """
    sections = []
    current_section = None
    current_subsection = None
    current_subsubsection = None
    current_list = None
    in_main_text = False    # Глобальный признак: найден ли глагол
    zero_section_content = []  # Контент до первого нумерованного раздела
    has_numbered_sections = False  # Флаг: есть ли в документе нумерованные разделы
    section_numbering_started = False
    
    for i, paragraph in enumerate(paragraphs):
        text = paragraph
        logger.debug(f"Обрабатываю параграф {i}: {text[:50]}...")
        
        # Проверяем, нужно ли перейти в основной текст (вызываем SpaCy только до первого глагола)
        if not in_main_text and SPACY_AVAILABLE:
            try:
                doc = nlp(text)
                verbs = [token.text for token in doc if token.pos_ == "VERB"]
                if verbs:
                    in_main_text = True
                    logger.debug(f"  ПЕРЕХОД В ОСНОВНОЙ ТЕКСТ (найден глагол: {verbs})")
                    # Найден глагол, значит мы в основном тексте, а все предыдущие нумерованные разделы - это оглавление
                    # (Допущение 1 - в оглавлении нет глаголов, если они есть, то это не будет работать.
                    #  Допущение 2 - в оглавлении могут быть ненумерованные параграфы. 
                    #                Иначе их можно было бы считать признаком началом основного текста)
                    # Удаляем все разделы оглавления, кроме первого с номером 0 (метаданные)
                    if sections:
                        if sections[0]['section_number'] == '0':
                            logger.debug(f"  Оставляю первый раздел с номером 0, удаляю остальные {len(sections) - 1} разделов")
                            sections[1:-1] = []
                        else:
                            logger.debug("  Удаляю все раздел, кроме последнего, так как первый раздел имеет номер не 0")
                            sections[:-1] = []
            except Exception as e:
                logger.warning(f"Ошибка анализа параграфа {i} с SpaCy: {e}")

        
        text_number = _extract_number_from_text(text)
        if text_number == 1:
            section_numbering_started = True

        # 1. Проверяем, является ли это маркером раздела (1., 2., 3.)
        if (_has_section_numbering_pattern(text) and not _is_subsection_marker(text) and not _is_subsubsection_marker(text) 
            and _is_section_not_list(text, in_main_text, current_section, current_subsection, current_subsubsection, current_list)
            and (text_number == 1 or section_numbering_started)):
            logger.debug(f"  Найден маркер РАЗДЕЛА: {text}")
            has_numbered_sections = True

            previous_content = []
            if text_number == 1 and sections and not in_main_text:
                # Переносим все предыдущие секции в нулевой раздел
                for section in sections:
                    if section['section_number'] == '0':
                        zero_section = section
                        continue
                    if section['section_title']:    # Заголовок
                        previous_content.append(section['section_number'] + ' ' + section['section_title'])
                    if section['content']:          # Контент
                        previous_content.append("\n" + section['content'])
                
                if not zero_section:
                  # Создаем нулевой раздел с накопленным контентом
                  zero_section = {
                      'section_number': '0',
                      'section_title': '',
                      'content': '\n'.join(previous_content),
                      'subsections': []
                  }
                else:
                  zero_section['content'] += '\n' + '\n'.join(previous_content)
                sections.clear()
                sections.append(zero_section)
                logger.debug(f"  Перенесен контент предыдущих секций в нулевой раздел")
            
            # Если есть накопленный контент нулевого раздела, создаем для него отдельный раздел
            if zero_section_content:
                zero_section = {
                    'section_number': '0',
                    'section_title': '',
                    'content': '\n'.join(zero_section_content),
                    'subsections': []
                }
                sections.insert(0, zero_section)
                zero_section_content = []
                logger.debug(f"  Создан нулевой раздел с {len(zero_section['content'])} символов контента")
            
            # Завершаем текущий список, если есть
            if current_list:
                _finalize_list(current_list, current_section or current_subsection)
                current_list = None
            
            # Создаем новый раздел
            section_number = _extract_number_from_text(text)
            section_title = re.sub(r'^\d+\.?\s*', '', text).strip()
            
            current_section = {
                'section_number': str(section_number),
                'section_title': section_title,
                'content': '',
                'subsections': []
            }
            
            sections.append(current_section)
            current_subsection = None  # Сбрасываем текущий подраздел
            current_subsubsection = None  # Сбрасываем текущий подподраздел
            current_list = None  # Сбрасываем текущий список
            logger.debug(f"  Создан новый раздел: {section_number} - {section_title}")
        
        # 2. Проверяем, является ли это маркером подраздела (1.1., 2.1.)
        elif (_is_subsection_marker(text) and _is_section_not_list(text, in_main_text, current_section, current_subsection, current_subsubsection, current_list)):
            logger.debug(f"  Найден маркер ПОДРАЗДЕЛА: {text}")
            has_numbered_sections = True
            
            # Если есть накопленный контент нулевого раздела, создаем для него отдельный раздел
            if zero_section_content:
                zero_section = {
                    'section_number': '0',
                    'section_title': '',
                    'content': '\n'.join(zero_section_content),
                    'subsections': []
                }
                sections.insert(0, zero_section)
                zero_section_content = []
                logger.debug(f"  Создан нулевой раздел с {len(zero_section['content'])} символов контента")
            
            if current_section:
                # Завершаем текущий список, если есть
                if current_list:
                    _finalize_list(current_list, current_section)
                    current_list = None
                
                # Создаем новый подраздел
                subsection_number = _extract_full_numbering(text)
                subsection_title = re.sub(r'^\d+\.\d+\.?\s*', '', text).strip()
                
                current_subsection = {
                    'subsection_number': subsection_number,
                    'subsection_title': subsection_title,
                    'content': '',
                    'subsubsections': []
                }
                
                current_section['subsections'].append(current_subsection)
                current_subsubsection = None  # Сбрасываем текущий подподраздел
                current_list = None  # Сбрасываем текущий список
                logger.debug(f"  Создан новый подраздел: {subsection_number} - {subsection_title}")
            else:
                logger.warning(f"  Подраздел {text} без родительского раздела")
        
        # 3. Проверяем, является ли это маркером подподраздела (1.1.1., 2.1.1.)
        elif (_is_subsubsection_marker(text) and _is_section_not_list(text, in_main_text, current_section, current_subsection, current_subsubsection, current_list)):
            logger.debug(f"  Найден маркер ПОДПОДРАЗДЕЛА: {text}")
            has_numbered_sections = True
            
            if current_subsection:
                # Завершаем текущий список, если есть
                if current_list:
                    _finalize_list(current_list, current_subsection)
                    current_list = None
                
                # Создаем новый подподраздел
                subsubsection_number = _extract_full_numbering(text)
                subsubsection_title = re.sub(r'^\d+\.\d+\.\d+\.?\s*', '', text).strip()
                # Если заголовок пустой, оставляем пустым
                if not subsubsection_title:
                    subsubsection_title = ""
                
                current_subsubsection = {
                    'subsubsection_number': subsubsection_number,
                    'subsubsection_title': subsubsection_title,
                    'content': ''
                }
                
                current_subsection['subsubsections'].append(current_subsubsection)
                logger.debug(f"  Создан новый подподраздел: {subsubsection_number} - {subsubsection_title}")
            else:
                logger.warning(f"  Подподраздел {text} без родительского подраздела")
                # Добавляем в контент текущего раздела или в нулевой раздел
                if current_section:
                    current_section['content'] += text + '\n'
                    logger.debug(f"  Добавлен контент к разделу {current_section.get('section_number')}")
                else:
                    zero_section_content.append(text)
                    logger.debug(f"  Добавлен контент в нулевой раздел")
        
        # 4. Проверяем, является ли это элементом нумерованного списка
        # Элементы списка НЕ могут содержать точки внутри номера (1.1, 2.2.1 - это разделы, не списки)
        elif (_is_numbered_list_item(text) and (current_section or current_subsection)):
            item_number = _extract_number_from_text(text)
            logger.debug(f"  Элемент нумерованного списка: {item_number}")
            
            # Определяем родительский элемент (раздел или подраздел)
            parent = current_subsection if current_subsection else current_section
            
            # Если это первый элемент списка или он больше предыдущего элемента
            if not current_list or item_number > _extract_number_from_text(current_list['items'][-1]):
                if not current_list:
                    # Начинаем новый список
                    current_list = {
                        'type': 'numbered_list',
                        'items': [],
                        'parent_section': parent
                    }
                
                current_list['items'].append(text)
                logger.debug(f"  Добавлен в список: {text}")
            else:
                # Номер меньше или содержит более одного числа - список закончен
                if current_list:
                    _finalize_list(current_list, parent)
                    current_list = None
                
                # Создаем новый раздел для этого элемента
                section_number = str(item_number)
                section_title = re.sub(r'^\d+\.?\s*', '', text).strip()
                
                current_section = {
                    'section_number': section_number,
                    'section_title': section_title,
                    'content': '',
                    'subsections': []
                }
                
                sections.append(current_section)
                current_subsection = None
                current_list = None  # Сбрасываем текущий список
                logger.debug(f"  Список закончен, создан новый раздел: {section_number} - {section_title}")
        
        # 5. Обычный контент
        else:
            # Определяем, куда добавлять контент (приоритет: подподраздел > подраздел > раздел)
            target = current_subsubsection if current_subsubsection else (current_subsection if current_subsection else current_section)
            
            if target:
                # Добавляем контент к существующему разделу/подразделу
                if target['content']:
                    target['content'] += '\n' + text
                else:
                    target['content'] = text
                
                # Определяем тип элемента для логирования
                if current_subsubsection:
                    element_type = 'подподразделу'
                    element_number = target.get('subsubsection_number')
                elif current_subsection:
                    element_type = 'подразделу'
                    element_number = target.get('subsection_number')
                else:
                    element_type = 'разделу'
                    element_number = target.get('section_number')
                    
                logger.debug(f"  Добавлен контент к {element_type} {element_number}")
            else:
                # Нет текущего раздела - добавляем в нулевой раздел
                zero_section_content.append(text)
                logger.debug(f"  Добавлен контент в нулевой раздел")
    
    # Завершаем последний список, если есть
    if current_list:
        parent = current_subsection if current_subsection else current_section
        if parent:
            _finalize_list(current_list, parent)
    
    # Если в документе вообще нет нумерованных разделов, создаем единственный нулевой раздел
    if not has_numbered_sections and zero_section_content:
        zero_section = {
            'section_number': '0',
            'section_title': '',
            'content': '\n'.join(zero_section_content),
            'subsections': []
        }
        sections.append(zero_section)
        logger.debug(f"  Документ без нумерации - создан единственный раздел с {len(zero_section['content'])} символов контента")
    
    # Если остался неиспользованный контент нулевого раздела (что не должно случиться после наших изменений)
    elif zero_section_content:
        zero_section = {
            'section_number': '0',
            'section_title': '',
            'content': '\n'.join(zero_section_content),
            'subsections': []
        }
        sections.insert(0, zero_section)
        logger.debug(f"  Добавлен нулевой раздел в начало с {len(zero_section['content'])} символов контента")
    
    return sections


def _finalize_list(list_data: Dict[str, Any], parent_element: Dict[str, Any]) -> None:
    """
    Завершает нумерованный список и добавляет его в контент родительского элемента
    
    Args:
        list_data: Данные списка
        parent_element: Родительский элемент (раздел или подраздел)
    """
    if not list_data['items'] or not parent_element:
        return
    
    # Формируем текст списка
    list_text = '\n'.join(list_data['items'])
    
    # Добавляем к контенту родительского элемента
    if parent_element['content']:
        parent_element['content'] += '\n' + list_text
    else:
        parent_element['content'] = list_text
    
    # Определяем тип родительского элемента для логирования
    element_type = 'подразделу' if 'subsection_number' in parent_element else 'разделу'
    element_number = parent_element.get('subsection_number', parent_element.get('section_number'))
    
    logger.debug(f"Добавлен нумерованный список к {element_type} {element_number}")


def _fallback_parse(text: str) -> Dict[str, Any]:
    """
    Fallback парсер без SpaCy
    
    Args:
        text (str): Исходный текст
        
    Returns:
        Dict: Базовая структура
    """
    logger.warning("Используется fallback парсер")
    
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    return {
        'sections': [{
            'section_number': '0',
            'section_title': '',
            'content': '\n'.join(lines),
            'subsections': []
        }]
    }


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
                'subsections': []
            }]
        }, indent=2, ensure_ascii=False) 

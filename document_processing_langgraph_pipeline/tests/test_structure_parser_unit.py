#!/usr/bin/env python3
"""
Unit-тесты для парсера структуры документов
"""

import pytest
import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent / "src"))

from processing.structure_parser import (
    parse_document_to_dict,
    parse_document_to_json,
    _is_section_not_list,
    _is_numbered_list_item,
    _is_subsection_marker,
    _is_subsubsection_marker,
    _extract_number_from_text,
    _extract_full_numbering,
    _has_section_numbering_pattern
)


class TestStructureParser:
    """Тесты для парсера структуры документов"""
    
    def test_parse_document_with_metadata(self):
        """Тест парсинга документа с метаданными"""
        text = """экз. № 1
Для служебного пользования
2 отдел разработки ПО
12.08.2025

Принципы работы системы обработки документов
(проект)

1. Введение

В данном документе рассматриваются основные принципы работы системы обработки документов.

2. Основная часть

2.1. Архитектура системы

Система состоит из нескольких модулей:
- Модуль извлечения структуры
- Модуль лингвистического анализа

2.2. Этапы обработки

Обработка документа включает следующие этапы:
1. Проверка кэша
2. Извлечение структуры
3. Лингвистический анализ

2.2.1. 
Проверяем кэш

3. Заключение

Предложенная архитектура позволяет эффективно обрабатывать документы."""

        result = parse_document_to_dict(text)
        
        # Проверяем наличие нулевого раздела с метаданными
        assert len(result['sections']) >= 2
        assert result['sections'][0]['section_number'] == '0'
        assert 'экз. № 1' in result['sections'][0]['content']
        assert '2 отдел разработки ПО' in result['sections'][0]['content']
        assert '12.08.2025' in result['sections'][0]['content']
        
        # Проверяем основные разделы
        section_1 = next(s for s in result['sections'] if s['section_number'] == '1')
        assert section_1['section_title'] == 'Введение'
        
        section_2 = next(s for s in result['sections'] if s['section_number'] == '2')
        assert section_2['section_title'] == 'Основная часть'
        
        # Проверяем подразделы
        assert len(section_2['subsection']) >= 2
        subsection_2_1 = next(s for s in section_2['subsection'] if s['subsection_number'] == '2.1')
        assert subsection_2_1['subsection_title'] == 'Архитектура системы'
        
        subsection_2_2 = next(s for s in section_2['subsection'] if s['subsection_number'] == '2.2')
        assert subsection_2_2['subsection_title'] == 'Этапы обработки'
        
        # Проверяем, что нумерованный список добавлен в контент подраздела 2.2
        assert '1. Проверка кэша' in subsection_2_2['content']
        assert '2. Извлечение структуры' in subsection_2_2['content']
        assert '3. Лингвистический анализ' in subsection_2_2['content']
        
        # Проверяем подподразделы
        assert len(subsection_2_2['subsubsection']) >= 1
        subsubsection_2_2_1 = next(s for s in subsection_2_2['subsubsection'] if s['subsubsection_number'] == '2.2.1')
        assert 'Проверяем кэш' in subsubsection_2_2_1['content']
        
        # Проверяем раздел "3. Заключение"
        section_3 = next(s for s in result['sections'] if s['section_number'] == '3')
        assert section_3['section_title'] == 'Заключение'
        assert 'Предложенная архитектура' in section_3['content']

    def test_parse_document_simple(self):
        """Тест парсинга простого документа"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

2. Основная часть

Основное содержание документа.

3. Заключение

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        assert len(result['sections']) == 3
        assert result['sections'][0]['section_number'] == '1'
        assert result['sections'][0]['section_title'] == 'Введение'
        assert result['sections'][1]['section_number'] == '2'
        assert result['sections'][1]['section_title'] == 'Основная часть'
        assert result['sections'][2]['section_number'] == '3'
        assert result['sections'][2]['section_title'] == 'Заключение'

    def test_parse_document_with_numbered_list(self):
        """Тест парсинга документа с нумерованным списком"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

2. Основная часть

Обработка включает следующие этапы:
1. Первый этап
2. Второй этап
3. Третий этап

3. Заключение

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        section_2 = next(s for s in result['sections'] if s['section_number'] == '2')
        assert '1. Первый этап' in section_2['content']
        assert '2. Второй этап' in section_2['content']
        assert '3. Третий этап' in section_2['content']

    def test_parse_document_json(self):
        """Тест парсинга в JSON"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

2. Основная часть

Основное содержание документа."""

        json_result = parse_document_to_json(text)
        
        assert isinstance(json_result, str)
        assert '"sections"' in json_result
        assert '"section_number"' in json_result
        assert '"section_title"' in json_result

    def test_parse_empty_document(self):
        """Тест парсинга пустого документа"""
        result = parse_document_to_dict("")
        
        assert 'sections' in result
        assert len(result['sections']) == 1
        assert result['sections'][0]['section_number'] == '0'

    def test_parse_document_without_numbering(self):
        """Тест парсинга документа без нумерации"""
        text = """Заголовок документа

Основное содержание документа.

Дополнительная информация."""

        result = parse_document_to_dict(text)
        
        assert len(result['sections']) == 1
        assert result['sections'][0]['section_number'] == '0'
        assert 'Заголовок документа' in result['sections'][0]['content']
        assert 'Основное содержание документа' in result['sections'][0]['content']


class TestHelperFunctions:
    """Тесты для вспомогательных функций"""
    
    def test_is_section_not_list(self):
        """Тест функции _is_section_not_list"""
        # Именованные разделы - всегда разделы
        assert _is_section_not_list("Раздел 1. Введение", True, {}, {}, None, None) == True
        assert _is_section_not_list("Глава 2. Основная часть", True, {}, {}, None, None) == True
        
        # Подразделы - всегда разделы
        assert _is_section_not_list("1.1. Основные понятия", True, {}, {}, None, None) == True
        assert _is_section_not_list("2.1. Архитектура", True, {}, {}, None, None) == True
        
        # Подподразделы - всегда разделы
        assert _is_section_not_list("1.1.1. Детали", True, {}, {}, None, None) == True
        
        # Если глаголы не найдены - вероятно раздел
        assert _is_section_not_list("1. Введение", False, {}, {}, None, None) == True
        assert _is_section_not_list("2. Основная часть", False, {}, {}, None, None) == True
        
        # Критическая логика: если в разделе и найдены глаголы
        current_section = {'section_number': '2'}
        
        # Номер 1 - элемент списка
        assert _is_section_not_list("1. Проверка кэша", True, current_section, {}, None, None) == False
        
        # Номер 3, не в списке - раздел
        assert _is_section_not_list("3. Заключение", True, current_section, {}, None, None) == True
        
        # Номер 2, в активном списке - элемент списка
        current_list = {'items': ['1. Первый']}
        assert _is_section_not_list("2. Второй", True, current_section, {}, None, current_list) == False

    def test_is_numbered_list_item(self):
        """Тест функции _is_numbered_list_item"""
        # Элементы списка
        assert _is_numbered_list_item("1. Первый пункт") == True
        assert _is_numbered_list_item("2. Второй пункт") == True
        assert _is_numbered_list_item("1 Первый пункт") == True
        assert _is_numbered_list_item("2 Второй пункт") == True
        
        # НЕ элементы списка (подразделы)
        assert _is_numbered_list_item("1.1. Подраздел") == False
        assert _is_numbered_list_item("2.1. Подраздел") == False
        assert _is_numbered_list_item("1.1.1. Подподраздел") == False
        
        # НЕ элементы списка (обычный текст)
        assert _is_numbered_list_item("Обычный текст") == False
        assert _is_numbered_list_item("Раздел 1. Введение") == False

    def test_is_subsection_marker(self):
        """Тест функции _is_subsection_marker"""
        # Подразделы
        assert _is_subsection_marker("1.1. Основные понятия") == True
        assert _is_subsection_marker("2.1. Архитектура системы") == True
        assert _is_subsection_marker("1.1 Основные понятия") == True
        
        # НЕ подразделы
        assert _is_subsection_marker("1. Введение") == False
        assert _is_subsection_marker("2. Основная часть") == False
        assert _is_subsection_marker("1.1.1. Подподраздел") == False
        assert _is_subsection_marker("Обычный текст") == False

    def test_is_subsubsection_marker(self):
        """Тест функции _is_subsubsection_marker"""
        # Подподразделы
        assert _is_subsubsection_marker("1.1.1. Детали") == True
        assert _is_subsubsection_marker("2.1.1. Подробности") == True
        assert _is_subsubsection_marker("1.1.1 Детали") == True
        
        # НЕ подподразделы
        assert _is_subsubsection_marker("1. Введение") == False
        assert _is_subsubsection_marker("1.1. Основные понятия") == False
        assert _is_subsubsection_marker("Обычный текст") == False

    def test_extract_number_from_text(self):
        """Тест функции _extract_number_from_text"""
        # Обычные номера
        assert _extract_number_from_text("1. Введение") == 1
        assert _extract_number_from_text("2. Основная часть") == 2
        assert _extract_number_from_text("3. Заключение") == 3
        
        # Номера без точки
        assert _extract_number_from_text("1 Введение") == 1
        assert _extract_number_from_text("2 Основная часть") == 2
        
        # Именованные разделы
        assert _extract_number_from_text("Раздел 1. Введение") == 1
        assert _extract_number_from_text("Глава 2. Основная часть") == 2
        
        # Некорректные случаи
        assert _extract_number_from_text("Обычный текст") == 0
        assert _extract_number_from_text("") == 0

    def test_extract_full_numbering(self):
        """Тест функции _extract_full_numbering"""
        # Разделы
        assert _extract_full_numbering("1. Введение") == "1"
        assert _extract_full_numbering("2. Основная часть") == "2"
        
        # Подразделы
        assert _extract_full_numbering("1.1. Основные понятия") == "1.1"
        assert _extract_full_numbering("2.1. Архитектура") == "2.1"
        
        # Подподразделы
        assert _extract_full_numbering("1.1.1. Детали") == "1.1.1"
        assert _extract_full_numbering("2.1.1. Подробности") == "2.1.1"
        
        # Некорректные случаи
        assert _extract_full_numbering("Обычный текст") == ""
        assert _extract_full_numbering("") == ""

    def test_has_section_numbering_pattern(self):
        """Тест функции _has_section_numbering_pattern"""
        # Обычные разделы
        assert _has_section_numbering_pattern("1. Введение") == True
        assert _has_section_numbering_pattern("2. Основная часть") == True
        assert _has_section_numbering_pattern("3. Заключение") == True
        
        # Номера без точки
        assert _has_section_numbering_pattern("1 Введение") == True
        assert _has_section_numbering_pattern("2 Основная часть") == True
        
        # Именованные разделы
        assert _has_section_numbering_pattern("Раздел 1. Введение") == True
        assert _has_section_numbering_pattern("Глава 2. Основная часть") == True
        assert _has_section_numbering_pattern("Часть 3. Заключение") == True
        
        # НЕ разделы
        assert _has_section_numbering_pattern("Обычный текст") == False
        assert _has_section_numbering_pattern("") == False
        assert _has_section_numbering_pattern("1.1. Подраздел") == False  # Подразделы не должны соответствовать паттерну разделов


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

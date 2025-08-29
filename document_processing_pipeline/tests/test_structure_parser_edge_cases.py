#!/usr/bin/env python3
"""
Тесты для edge cases парсера структуры документов
"""

import pytest
import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent / "src"))

from processing.structure_parser import parse_document_to_dict


class TestEdgeCases:
    """Тесты для граничных случаев"""
    
    def test_metadata_with_numbered_sections(self):
        """Тест метаданных с нумерованными разделами"""
        text = """экз. № 1
2 отдел разработки ПО
12.08.2025

Принципы работы системы обработки документов
(проект)

1. Введение

В данном документе рассматриваются основные принципы."""

        result = parse_document_to_dict(text)
        
        # Проверяем, что метаданные попали в нулевой раздел
        assert result['sections'][0]['section_number'] == '0'
        metadata_content = result['sections'][0]['content']
        assert 'экз. № 1' in metadata_content
        assert '2 отдел разработки ПО' in metadata_content
        assert '12.08.2025' in metadata_content
        assert 'Принципы работы системы' in metadata_content
        assert '(проект)' in metadata_content

    def test_section_3_conclusion_not_list(self):
        """Тест что '3. Заключение' интерпретируется как раздел, а не элемент списка"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

2. Основная часть

Обработка включает следующие этапы:
1. Первый этап
2. Второй этап

3. Заключение

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        # Проверяем, что "3. Заключение" создало отдельный раздел
        section_3 = next((s for s in result['sections'] if s['section_number'] == '3'), None)
        assert section_3 is not None
        assert section_3['section_title'] == 'Заключение'
        assert 'Выводы по документу' in section_3['content']

    def test_numbered_list_in_subsection(self):
        """Тест нумерованного списка внутри подраздела"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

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

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        section_2 = next(s for s in result['sections'] if s['section_number'] == '2')
        subsection_2_2 = next(s for s in section_2['subsection'] if s['subsection_number'] == '2.2')
        
        # Проверяем, что нумерованный список добавлен в контент подраздела
        assert '1. Проверка кэша' in subsection_2_2['content']
        assert '2. Извлечение структуры' in subsection_2_2['content']
        assert '3. Лингвистический анализ' in subsection_2_2['content']
        
        # Проверяем, что подподраздел создан
        assert len(subsection_2_2['subsubsection']) >= 1
        subsubsection_2_2_1 = next(s for s in subsection_2_2['subsubsection'] if s['subsubsection_number'] == '2.2.1')
        assert 'Проверяем кэш' in subsubsection_2_2_1['content']

    def test_multiple_numbered_lists(self):
        """Тест нескольких нумерованных списков в разных разделах"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

2. Основная часть

Обработка включает следующие этапы:
1. Первый этап
2. Второй этап

3. Дополнительная часть

Дополнительные этапы:
1. Дополнительный этап 1
2. Дополнительный этап 2

4. Заключение

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        # Проверяем, что оба списка правильно обработаны
        section_2 = next(s for s in result['sections'] if s['section_number'] == '2')
        assert '1. Первый этап' in section_2['content']
        assert '2. Второй этап' in section_2['content']
        
        section_3 = next(s for s in result['sections'] if s['section_number'] == '3')
        assert '1. Дополнительный этап 1' in section_3['content']
        assert '2. Дополнительный этап 2' in section_3['content']

    def test_nested_structure(self):
        """Тест вложенной структуры с подразделами и подподразделами"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

2. Основная часть

2.1. Архитектура системы

Система состоит из нескольких модулей.

2.1.1. Основные модули

Основные модули системы:
- Модуль извлечения структуры
- Модуль лингвистического анализа

2.1.2. Дополнительные модули

Дополнительные модули:
- Модуль кэширования
- Модуль логирования

2.2. Этапы обработки

Обработка документа включает следующие этапы:
1. Проверка кэша
2. Извлечение структуры
3. Лингвистический анализ

3. Заключение

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        section_2 = next(s for s in result['sections'] if s['section_number'] == '2')
        subsection_2_1 = next(s for s in section_2['subsection'] if s['subsection_number'] == '2.1')
        
        # Проверяем подподразделы
        assert len(subsection_2_1['subsubsection']) == 2
        
        subsubsection_2_1_1 = next(s for s in subsection_2_1['subsubsection'] if s['subsubsection_number'] == '2.1.1')
        assert subsubsection_2_1_1['subsubsection_title'] == 'Основные модули'
        assert 'Модуль извлечения структуры' in subsubsection_2_1_1['content']
        
        subsubsection_2_1_2 = next(s for s in subsection_2_1['subsubsection'] if s['subsubsection_number'] == '2.1.2')
        assert subsubsection_2_1_2['subsubsection_title'] == 'Дополнительные модули'
        assert 'Модуль кэширования' in subsubsection_2_1_2['content']

    def test_empty_subsubsection_title(self):
        """Тест подподраздела с пустым заголовком"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

2. Основная часть

2.1. Архитектура системы

Система состоит из нескольких модулей.

2.1.1. 
Описание основных модулей.

3. Заключение

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        section_2 = next(s for s in result['sections'] if s['section_number'] == '2')
        subsection_2_1 = next(s for s in section_2['subsection'] if s['subsection_number'] == '2.1')
        
        # Проверяем подподраздел с пустым заголовком
        assert len(subsection_2_1['subsubsection']) == 1
        subsubsection_2_1_1 = subsection_2_1['subsubsection'][0]
        assert subsubsection_2_1_1['subsubsection_number'] == '2.1.1'
        assert subsubsection_2_1_1['subsubsection_title'] == ''  # Пустой заголовок
        assert 'Описание основных модулей' in subsubsection_2_1_1['content']

    def test_unnumbered_sections(self):
        """Тест разделов без нумерации"""
        text = """Введение

В данном документе рассматриваются основные принципы.

Основная часть

Основное содержание документа.

Заключение

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        # Должен быть создан единственный нулевой раздел
        assert len(result['sections']) == 1
        assert result['sections'][0]['section_number'] == '0'
        assert 'Введение' in result['sections'][0]['content']
        assert 'Основная часть' in result['sections'][0]['content']
        assert 'Заключение' in result['sections'][0]['content']

    def test_mixed_numbering_formats(self):
        """Тест смешанных форматов нумерации"""
        text = """1. Введение

В данном документе рассматриваются основные принципы.

Раздел 2. Основная часть

Основное содержание документа.

3. Заключение

Выводы по документу."""

        result = parse_document_to_dict(text)
        
        # Проверяем, что все разделы правильно обработаны
        assert len(result['sections']) == 3
        
        section_1 = next(s for s in result['sections'] if s['section_number'] == '1')
        assert section_1['section_title'] == 'Введение'
        
        section_2 = next(s for s in result['sections'] if s['section_number'] == '2')
        assert section_2['section_title'] == 'Раздел 2. Основная часть'
        
        section_3 = next(s for s in result['sections'] if s['section_number'] == '3')
        assert section_3['section_title'] == 'Заключение'

    def test_very_long_document(self):
        """Тест очень длинного документа"""
        text = """1. Введение

В данном документе рассматриваются основные принципы работы системы обработки документов.

2. Основная часть

2.1. Архитектура системы

Система состоит из нескольких модулей:
- Модуль извлечения структуры
- Модуль лингвистического анализа
- Модуль анализа семантических ролей
- Модуль LLM обработки

2.2. Этапы обработки

Обработка документа включает следующие этапы:
1. Проверка кэша
2. Извлечение структуры
3. Лингвистический анализ
4. Анализ семантических ролей
5. LLM обработка

2.2.1. 
Проверяем кэш

2.2.2. 
Извлекаем структуру

2.2.3. 
Выполняем лингвистический анализ

2.2.4. Анализ семантических ролей
Анализируем семантические роли

2.2.5. LLM обработка
Выполняем LLM обработку

3. Заключение

Предложенная архитектура позволяет эффективно обрабатывать документы с использованием различных подходов."""

        result = parse_document_to_dict(text)
        
        # Проверяем общую структуру
        assert len(result['sections']) == 3
        
        section_2 = next(s for s in result['sections'] if s['section_number'] == '2')
        assert len(section_2['subsection']) == 2
        
        subsection_2_2 = next(s for s in section_2['subsection'] if s['subsection_number'] == '2.2')
        assert len(subsection_2_2['subsubsection']) == 5
        
        # Проверяем, что нумерованный список добавлен в контент
        assert '1. Проверка кэша' in subsection_2_2['content']
        assert '5. LLM обработка' in subsection_2_2['content']


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

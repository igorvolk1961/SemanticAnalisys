#!/usr/bin/env python3
"""
Тест парсера структуры документов
"""

import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent / "src"))

from stages.structure_parser import parse_document_to_dict, parse_document_to_json

def test_parser():
    """Тестирование парсера"""
    
    test_text = """
    1. Введение
    
    В данном документе рассматриваются основные принципы работы системы обработки документов.
    
    1.1. Общие положения
    
    Система - это совокупность взаимосвязанных элементов, предназначенных для решения определенных задач.
    
    1.1.1. Детали
    
    Детальное описание системы.
    
    a) Первый пункт
    
    Описание первого пункта.
    
    б) Второй пункт
    
    Описание второго пункта.
    
    1.2. Основные понятия
    
    Документ - это структурированный текст, содержащий информацию в определенном формате.
    
    1.2.1. Классификация
    
    Различные типы документов.
    
    1) Тип 1
    
    Описание первого типа.
    
    2) Тип 2
    
    Описание второго типа.
    
    2. Основная часть
    
    2.1. Методы исследования
    
    2.1.1. Качественные методы
    
    Анализ текста и интервью.
    
    2.1.2. Количественные методы
    
    Статистический анализ данных.
    
    3. Результаты
    
    3.1. Результаты качественных методов
    
    Выявлены основные паттерны.
    
    3.2. Результаты количественных методов
    
    Получены статистически значимые результаты.
    
    A. Приложения
    
    A.1. Дополнительные материалы
    
    Графики и диаграммы.
    
    A.2. Вспомогательные данные
    
    Таблицы с исходными данными.
    """
    
    print("🧪 Тестирование парсера структуры документов")
    print("=" * 50)
    
    try:
        # Тест парсинга в словарь
        print("📝 Тест 1: Парсинг в словарь")
        dict_result = parse_document_to_dict(test_text)
        print(f"✅ Успешно! Количество основных разделов: {len(dict_result['sections'])}")
        
        # Показываем структуру
        print("\n📊 Структура документа:")
        for section in dict_result['sections']:
            print(f"  {section['section_number']} {section['section_title']}")
            for subsection in section.get('subsection', []):
                print(f"    {subsection['section_number']} {subsection['section_title']}")
                for subsubsection in subsection.get('subsection', []):
                    print(f"      {subsubsection['section_number']} {subsubsection['section_title']}")
        
        # Тест парсинга в JSON
        print("\n📝 Тест 2: Парсинг в JSON")
        json_result = parse_document_to_json(test_text)
        print("✅ Успешно! JSON сгенерирован")
        print(f"Длина JSON: {len(json_result)} символов")
        
        print("\n🎉 Все тесты пройдены успешно!")
        
    except Exception as e:
        print(f"❌ Ошибка тестирования: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_parser() 
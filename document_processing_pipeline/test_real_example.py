#!/usr/bin/env python3
"""
Тест исправленного парсера на реальном примере
"""

import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent / "src"))

from stages.structure_parser import parse_document_to_dict

def test_real_example():
    """Тестируем на реальном примере из example.txt"""
    
    test_text = """экз.№1
2 отдел разработки ПО
26.08.2025

Принципы работы системы обработки документов
(проект)

1. Введение

В данном документе рассматриваются основные принципы работы системы обработки документов.

1.1. Основные понятия

Система - это совокупность взаимосвязанных элементов, предназначенных для решения определенных задач.

Документ - это структурированный текст, содержащий информацию в определенном формате.

1.2. Цели и задачи

Основной целью системы является автоматическая обработка документов с использованием гибридного подхода.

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

3. Заключение

Предложенная архитектура позволяет эффективно обрабатывать документы с использованием различных подходов."""
    
    print("🧪 Тестирование исправленного парсера на реальном примере")
    print("=" * 70)
    
    try:
        result = parse_document_to_dict(test_text)
        
        print(f"✅ Парсинг завершен! Количество разделов: {len(result['sections'])}")
        
        print("\n📊 Результат парсинга:")
        print("-" * 50)
        
        for section in result['sections']:
            print(f"Раздел: {section['section_number']} {section['section_title']}")
            if section.get('content'):
                content_preview = section['content'][:100] + "..." if len(section['content']) > 100 else section['content']
                print(f"  Контент: {content_preview}")
            
            for subsection in section.get('subsection', []):
                print(f"  Подраздел: {subsection['section_number']} {subsection['section_title']}")
                if subsection.get('content'):
                    content_preview = subsection['content'][:100] + "..." if len(subsection['content']) > 100 else subsection['content']
                    print(f"    Контент: {content_preview}")
                
                for subsubsection in subsection.get('subsection', []):
                    print(f"    Подподраздел: {subsubsection['section_number']} {subsubsection['section_title']}")
                    if subsubsection.get('content'):
                        content_preview = subsubsection['content'][:100] + "..." if len(subsubsection['content']) > 100 else subsubsection['content']
                        print(f"      Контент: {content_preview}")
        
        print("\n🔍 Анализ структуры:")
        print("-" * 50)
        
        # Проверяем, что метаданные попали в content первого раздела
        if result['sections']:
            first_section = result['sections'][0]
            print(f"Первый раздел: {first_section['section_number']} {first_section['section_title']}")
            if first_section.get('content'):
                print("Содержит метаданные:")
                content_lines = first_section['content'].split('\n')
                for line in content_lines[:5]:  # Показываем первые 5 строк
                    if line.strip():
                        print(f"  - {line.strip()}")
        
        print("\n✅ Тест завершен!")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_real_example() 
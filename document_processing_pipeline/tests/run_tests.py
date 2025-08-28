#!/usr/bin/env python3
"""
Запуск всех unit-тестов для парсера структуры документов
"""

import pytest
import sys
from pathlib import Path

def main():
    """Запуск всех тестов"""
    print("🧪 Запуск unit-тестов для парсера структуры документов")
    print("=" * 60)
    
    # Путь к тестам
    tests_dir = Path(__file__).parent
    
    # Список тестовых файлов
    test_files = [
        "test_structure_parser_unit.py",
        "test_structure_parser_edge_cases.py"
    ]
    
    # Запуск тестов
    args = [
        str(tests_dir / test_file) 
        for test_file in test_files
    ] + [
        "-v",  # подробный вывод
        "--tb=short",  # короткий traceback
        "--color=yes"  # цветной вывод
    ]
    
    exit_code = pytest.main(args)
    
    if exit_code == 0:
        print("\n🎉 Все тесты пройдены успешно!")
    else:
        print(f"\n❌ Тесты завершились с ошибками (код: {exit_code})")
    
    return exit_code

if __name__ == "__main__":
    sys.exit(main())

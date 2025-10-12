2#!/usr/bin/env python3
"""
Простой скрипт для запуска Document Processing Pipeline
"""

import sys
from pathlib import Path

# Добавляем путь к модулям2
sys.path.insert(0, str(Path(__file__).parent / "src"))

def main():
    """Главная функция"""
    print("🚀 Document Processing Pipeline")
    print("=" * 40)
    print("Выберите режим запуска:")
    print("1. API сервер (веб-интерфейс)")
    print("2. Прямой запуск пайплайна (отладка)")
    print("3. Тест кэша")
    print("4. Выход")
    
    while True:
        try:
            choice = input("\nВведите номер (1-4): ").strip()
            
            if choice == "1":
                print("\n🌐 Запуск API сервера...")
                from api.main import app
                import uvicorn
                from config import config
                
                api_config = config.get_api_config()
                uvicorn.run(
                    app,
                    host=api_config.get("host", "0.0.0.0"),
                    port=api_config.get("port", 8000),
                    reload=False  # Отключаем reload для простоты
                )
                break
                
            elif choice == "2":
                print("\n🔧 Прямой запуск пайплайна...")
                # Запускаем пайплайн напрямую
                import subprocess
                import os
                from config import config
                
                # Получаем настройки ручного режима
                manual_config = config.get_manual_mode_config()
                input_file = manual_config.get("input_file", "data/input/example.txt")
                output_file = manual_config.get("output_file", "data/output/result.json")
                output_format = manual_config.get("output_format", "json")
                create_dirs = manual_config.get("create_directories", True)
                
                print(f"📁 Входной файл: {input_file}")
                print(f"📄 Выходной файл: {output_file}")
                print(f"🔧 Формат вывода: {output_format}")
                
                # Создаем директории если нужно
                if create_dirs:
                    output_path = Path(output_file)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    print(f"✅ Директории созданы")
                
                # Получаем абсолютный путь к main.py
                main_path = Path(__file__).parent / "src" / "api" / "main.py"
                
                try:
                    # Запускаем main.py с флагами для ручного режима
                    result = subprocess.run([
                        sys.executable, str(main_path), 
                        "--direct",
                        "--input", input_file,
                        "--output", output_file,
                        "--format", output_format
                    ], cwd=Path(__file__).parent)
                    
                    if result.returncode != 0:
                        print("⚠️  Запуск завершился с ошибкой")
                    else:
                        print(f"✅ Обработка завершена. Результат сохранен в {output_file}")
                        
                except Exception as e:
                    print(f"❌ Ошибка запуска: {e}")
                break
                
            elif choice == "3":
                print("\n🧪 Тест кэша...")
                try:
                    from cache.manager import cache_manager
                    cache_info = cache_manager.get_cache_info()
                    print("📊 Информация о кэше:")
                    for key, value in cache_info.items():
                        print(f"   {key}: {value}")
                except Exception as e:
                    print(f"❌ Ошибка: {e}")
                break
                
            elif choice == "4":
                print("👋 До свидания!")
                break
                
            else:
                print("❌ Неверный выбор. Введите число от 1 до 4.")
                
        except KeyboardInterrupt:
            print("\n👋 Прервано пользователем")
            break
        except Exception as e:
            print(f"❌ Ошибка: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main() 

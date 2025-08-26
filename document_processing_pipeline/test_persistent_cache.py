#!/usr/bin/env python3
"""
Тестовый скрипт для демонстрации persistent кэша
"""

import sys
from pathlib import Path
import time

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent / "src"))

def test_persistent_cache():
    """Тестирование persistent кэша"""
    print("🧪 Тестирование Persistent Cache")
    print("=" * 50)
    
    try:
        # Импортируем менеджер кэша
        from cache.manager import cache_manager
        
        # Тест 1: Сохранение данных
        print("\n1. Сохранение данных в кэш...")
        test_data = {
            "text": "Это тестовый документ для проверки persistent кэша",
            "stage": "test_stage",
            "result": "Тестовый результат обработки"
        }
        
        success = cache_manager.set(
            test_data["text"], 
            test_data["stage"], 
            test_data["result"]
        )
        print(f"   Результат сохранения: {'✅' if success else '❌'}")
        
        # Тест 2: Получение данных
        print("\n2. Получение данных из кэша...")
        cached_result = cache_manager.get(test_data["text"], test_data["stage"])
        if cached_result:
            print(f"   ✅ Данные получены: {cached_result}")
        else:
            print("   ❌ Данные не найдены")
        
        # Тест 3: Информация о кэше
        print("\n3. Информация о кэше...")
        cache_info = cache_manager.get_cache_info()
        for key, value in cache_info.items():
            print(f"   {key}: {value}")
        
        # Тест 4: Принудительное сохранение
        print("\n4. Принудительное сохранение кэша...")
        save_success = cache_manager.force_save()
        print(f"   Результат сохранения: {'✅' if save_success else '❌'}")
        
        print("\n🎉 Тестирование завершено!")
        print("\n💡 Теперь перезапустите скрипт, чтобы увидеть, что кэш сохранился!")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_persistent_cache() 
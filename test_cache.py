#!/usr/bin/env python3
"""
Тестовый скрипт для проверки работы кэша фрагментов
"""

import json
import sys
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent / "document_processing_pipeline" / "src"))

from cache.manager import cache_manager

def test_cache():
    """Тестируем работу кэша фрагментов"""
    print("=== Тест кэша фрагментов ===")
    
    # Проверяем, что кэш работает
    if not cache_manager.is_working():
        print("❌ Кэш недоступен")
        return
    
    print("✅ Кэш доступен")
    
    # Пробуем получить результаты обработки фрагментов
    document_id = "doc_plan_dsu"
    cached_result = cache_manager.get(document_id, "fragment_processing")
    
    if cached_result:
        print(f"✅ Найден кэш для документа {document_id}")
        
        if isinstance(cached_result, dict):
            print("📄 Кэш в формате словаря")
            fragments = cached_result.get('fragments', [])
            total_fragments = cached_result.get('total_fragments', 0)
            processed_fragments = cached_result.get('processed_fragments', 0)
            
            print(f"📊 Статистика: {processed_fragments}/{total_fragments} фрагментов")
            
            if fragments:
                print(f"🔍 Найдено {len(fragments)} фрагментов в кэше:")
                for i, fragment in enumerate(fragments):
                    fragment_number = fragment.get('fragment_number', 'unknown')
                    global_fragment_number = fragment.get('global_fragment_number', 'unknown')
                    content_preview = fragment.get('content', '')[:100] + "..." if len(fragment.get('content', '')) > 100 else fragment.get('content', '')
                    
                    print(f"  {i+1}. fragment_number: {fragment_number}, global_fragment_number: {global_fragment_number}")
                    print(f"     content: {content_preview}")
                    print()
            else:
                print("❌ Фрагменты не найдены в кэше")
        else:
            print("📄 Кэш в формате объекта")
            print(f"📊 Статистика: {cached_result.processed_fragments}/{cached_result.total_fragments} фрагментов")
            
            if hasattr(cached_result, 'fragments') and cached_result.fragments:
                print(f"🔍 Найдено {len(cached_result.fragments)} фрагментов в кэше:")
                for i, fragment in enumerate(cached_result.fragments):
                    fragment_number = getattr(fragment, 'fragment_number', 'unknown')
                    global_fragment_number = getattr(fragment, 'global_fragment_number', 'unknown')
                    content_preview = getattr(fragment, 'content', '')[:100] + "..." if len(getattr(fragment, 'content', '')) > 100 else getattr(fragment, 'content', '')
                    
                    print(f"  {i+1}. fragment_number: {fragment_number}, global_fragment_number: {global_fragment_number}")
                    print(f"     content: {content_preview}")
                    print()
            else:
                print("❌ Фрагменты не найдены в кэше")
    else:
        print(f"❌ Кэш для документа {document_id} не найден")
    
    # Проверяем все ключи в кэше
    print("\n=== Все ключи в кэше ===")
    try:
        # Это упрощенная проверка - в реальности нужно использовать методы кэша
        cache_file = Path("document_processing_pipeline/cache/persistent_cache.json")
        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            print(f"📁 Найдено {len(cache_data)} записей в кэше:")
            for key in cache_data.keys():
                print(f"  - {key}")
        else:
            print("❌ Файл кэша не найден")
    except Exception as e:
        print(f"❌ Ошибка при чтении кэша: {e}")

if __name__ == "__main__":
    test_cache()

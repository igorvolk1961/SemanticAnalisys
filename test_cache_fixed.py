#!/usr/bin/env python3
"""
Исправленный тестовый скрипт для проверки работы кэша фрагментов
"""

import json
import sys
import hashlib
from pathlib import Path

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent / "document_processing_pipeline" / "src"))

from cache.manager import cache_manager

def test_cache():
    """Тестируем работу кэша фрагментов"""
    print("=== Тест кэша фрагментов (исправленный) ===")
    
    # Проверяем, что кэш работает
    if not cache_manager.is_working():
        print("❌ Кэш недоступен")
        return
    
    print("✅ Кэш доступен")
    
    # Читаем текст документа для создания правильного ключа
    try:
        with open('document_processing_pipeline/data/input/plan_dsu.txt', 'r', encoding='utf-8') as f:
            document_text = f.read()
        print(f"✅ Текст документа загружен ({len(document_text)} символов)")
    except Exception as e:
        print(f"❌ Ошибка загрузки текста документа: {e}")
        return
    
    # Создаем правильный ключ кэша
    cache_key = f"{document_text}:fragment_processing"
    key_hash = hashlib.md5(cache_key.encode()).hexdigest()
    print(f"🔑 Ключ кэша: {key_hash}")
    
    # Пробуем получить результаты обработки фрагментов
    cached_result = cache_manager.get(document_text, "fragment_processing")
    
    if cached_result:
        print(f"✅ Найден кэш для документа")
        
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
        print(f"❌ Кэш не найден")
    
    # Проверяем все ключи в кэше
    print("\n=== Все ключи в кэше ===")
    try:
        cache_file = Path("document_processing_pipeline/cache/persistent_cache.json")
        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                cache_data = json.load(f)
            
            print(f"📁 Найдено {len(cache_data)} записей в кэше:")
            for key in cache_data.keys():
                print(f"  - {key}")
                
                # Проверяем, есть ли фрагменты в этой записи
                entry = cache_data[key]
                if "data" in entry and isinstance(entry["data"], dict):
                    if "fragments" in entry["data"]:
                        fragments = entry["data"]["fragments"]
                        print(f"    📄 Фрагменты: {len(fragments)}")
                        for fragment in fragments:
                            fragment_number = fragment.get('fragment_number', 'unknown')
                            global_fragment_number = fragment.get('global_fragment_number', 'unknown')
                            print(f"      - fragment_number: {fragment_number}, global_fragment_number: {global_fragment_number}")
        else:
            print("❌ Файл кэша не найден")
    except Exception as e:
        print(f"❌ Ошибка при чтении кэша: {e}")

if __name__ == "__main__":
    test_cache()

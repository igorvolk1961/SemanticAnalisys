#!/usr/bin/env python3
"""
Скрипт для программного восстановления кэша
"""

import json
import shutil
from pathlib import Path

def restore_cache():
    """Восстанавливаем кэш из резервной копии"""
    print("=== Восстановление кэша из резервной копии ===")
    
    backup_file = Path("document_processing_pipeline/cache/persistent_cache copy.json")
    cache_file = Path("document_processing_pipeline/cache/persistent_cache.json")
    
    if not backup_file.exists():
        print("❌ Резервная копия не найдена")
        return False
    
    try:
        # Читаем резервную копию
        with open(backup_file, 'r', encoding='utf-8') as f:
            backup_data = json.load(f)
        
        print(f"✅ Резервная копия загружена: {len(backup_data)} записей")
        
        # Проверяем ключи
        keys = list(backup_data.keys())
        print(f"🔑 Ключи в резервной копии:")
        for key in keys:
            entry = backup_data[key]
            if "data" in entry and isinstance(entry["data"], dict):
                data = entry["data"]
                if "fragments" in data:
                    fragments = data["fragments"]
                    print(f"  - {key}: {len(fragments)} фрагментов")
                elif "sections" in data:
                    sections = data["sections"]
                    print(f"  - {key}: {len(sections)} секций")
                else:
                    print(f"  - {key}: неизвестный тип")
        
        # Создаем резервную копию текущего кэша
        if cache_file.exists():
            current_backup = Path("document_processing_pipeline/cache/persistent_cache_backup_before_restore.json")
            shutil.copy2(cache_file, current_backup)
            print(f"✅ Создана резервная копия текущего кэша: {current_backup}")
        
        # Восстанавливаем кэш
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(backup_data, f, ensure_ascii=False, indent=2)
        
        print(f"✅ Кэш восстановлен: {len(backup_data)} записей")
        
        # Проверяем восстановление
        with open(cache_file, 'r', encoding='utf-8') as f:
            restored_data = json.load(f)
        
        print(f"✅ Проверка восстановления: {len(restored_data)} записей")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка восстановления кэша: {e}")
        return False

if __name__ == "__main__":
    restore_cache()

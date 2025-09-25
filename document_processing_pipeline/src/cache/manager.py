"""
Менеджер кэширования с Redis и fallback на persistent in-memory кэш
"""

import json
import hashlib
import os
from typing import Optional, Any, Dict
import redis
from loguru import logger
import sys
from pathlib import Path
from datetime import datetime, timedelta

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from config import config


class CustomJSONEncoder(json.JSONEncoder):
    """Кастомный JSON encoder для обработки datetime объектов и set"""
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, set):
            return list(obj)
        return super().default(obj)


class CacheManager:
    """Менеджер кэширования (синглтон)"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(CacheManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        # Инициализируем только один раз
        if self._initialized:
            return
            
        self.cache_config = config.get_cache_config()
        self.redis_client = None
        self.memory_cache = {}  # Fallback in-memory кэш
        self.cache_file = Path("cache/persistent_cache.json")
        self._init_redis()
        self._load_persistent_cache()
        
        self._initialized = True
    
    def _init_redis(self):
        """Инициализация Redis соединения"""
        if not self.cache_config.enabled:
            logger.warning("Кэширование отключено")
            return
        
        try:
            self.redis_client = redis.Redis(
                host=self.cache_config.redis_host,
                port=self.cache_config.redis_port,
                db=self.cache_config.redis_db,
                decode_responses=True
            )
            
            # Проверка соединения
            self.redis_client.ping()
            logger.info("Redis соединение установлено")
            
        except Exception as e:
            logger.info(f"Redis недоступен ({e}), переключение на persistent in-memory кэш")  # Обычная ситуация, не ошибка
            self.redis_client = None
    
    def _load_persistent_cache(self):
        """Загрузка persistent кэша с диска"""
        if not self.cache_config.enabled:
            return
        
        try:
            # Создаем директорию для кэша, если её нет
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            
            if self.cache_file.exists():
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    cached_data = json.load(f)
                
                # Загружаем все записи без проверки просроченности
                self.memory_cache = {}
                
                for key, entry in cached_data.items():
                    try:
                        # Проверяем тип expires_at и конвертируем если нужно
                        expires_at = entry["expires_at"]
                        if isinstance(expires_at, str):
                            expires_at = datetime.fromisoformat(expires_at)
                        elif not isinstance(expires_at, datetime):
                            logger.warning(f"Некорректный тип expires_at для ключа {key}: {type(expires_at)}")
                            continue
                        
                        # Загружаем все записи независимо от даты
                        self.memory_cache[key] = {
                            "data": entry["data"],
                            "expires_at": expires_at,
                            "stage": entry.get("stage", "unknown")  # Загружаем имя этапа
                        }
                    except Exception as e:
                        logger.warning(f"Ошибка обработки записи кэша {key}: {e}")
                        continue
                
                logger.info(f"Загружено {len(self.memory_cache)} записей из persistent кэша")
            else:
                logger.info("Persistent кэш не найден, создается новый")
                
        except Exception as e:
            logger.exception(f"Ошибка загрузки persistent кэша: {e}")  # Критическая ошибка
            self.memory_cache = {}
    
    def _save_persistent_cache(self):
        """Сохранение persistent кэша на диск"""
        if not self.cache_config.enabled:
            return
        
        try:
            # Подготавливаем данные для сохранения
            cache_data = {}
            for key, entry in self.memory_cache.items():
                try:
                    expires_at = entry["expires_at"]
                    if isinstance(expires_at, datetime):
                        expires_at_str = expires_at.isoformat()
                    elif isinstance(expires_at, str):
                        expires_at_str = expires_at
                    else:
                        logger.warning(f"Некорректный тип expires_at для ключа {key}: {type(expires_at)}")
                        continue
                    
                    cache_data[key] = {
                        "data": entry["data"],
                        "expires_at": expires_at_str,
                        "stage": entry.get("stage", "unknown")  # Сохраняем имя этапа
                    }
                except Exception as e:
                    logger.warning(f"Ошибка подготовки записи кэша {key} для сохранения: {e}")
                    continue
            
            # Сохраняем в JSON файл
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2, cls=CustomJSONEncoder)
            
            logger.debug(f"Persistent кэш сохранен: {len(cache_data)} записей")
            
        except Exception as e:
            logger.exception(f"Ошибка сохранения persistent кэша: {e}")  # Критическая ошибка
    
    def _cleanup_expired_entries(self):
        """Очистка просроченных записей из кэша"""
        current_time = datetime.now()
        expired_keys = []
        
        for key, entry in self.memory_cache.items():
            try:
                expires_at = entry["expires_at"]
                if isinstance(expires_at, str):
                    expires_at = datetime.fromisoformat(expires_at)
                elif not isinstance(expires_at, datetime):
                    logger.warning(f"Некорректный тип expires_at для ключа {key}: {type(expires_at)}")
                    expired_keys.append(key)  # Удаляем некорректные записи
                    continue
                
                # Не проверяем дату - не удаляем записи как просроченные
                pass
            except Exception as e:
                logger.warning(f"Ошибка проверки expires_at для ключа {key}: {e}")
                expired_keys.append(key)  # Удаляем проблемные записи
        
        for key in expired_keys:
            del self.memory_cache[key]
        
        if expired_keys:
            logger.debug(f"Удалено {len(expired_keys)} просроченных записей")
            self._save_persistent_cache()
    
    def _generate_cache_key(self, text: str, stage: str) -> str:
        """Генерация ключа кэша"""
        # Создаем хеш от текста и этапа
        content = f"{text}:{stage}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, text: str, stage: str) -> Optional[Dict[str, Any]]:
        """Получение данных из кэша"""
        if not self.cache_config.enabled:
            return None
        
        try:
            # Не очищаем просроченные записи
            pass
            
            cache_key = self._generate_cache_key(text, stage)
            
            # Сначала пробуем Redis
            if self.redis_client:
                cached_data = self.redis_client.get(cache_key)
                if cached_data:
                    logger.info(f"Redis кэш-попадание для этапа {stage}")
                    redis_data = json.loads(cached_data)
                    # Возвращаем только данные, без метаданных
                    return redis_data.get("data", redis_data)
            
            # Fallback на persistent in-memory кэш
            if cache_key in self.memory_cache:
                cache_entry = self.memory_cache[cache_key]
                try:
                    expires_at = cache_entry["expires_at"]
                    if isinstance(expires_at, str):
                        expires_at = datetime.fromisoformat(expires_at)
                    elif not isinstance(expires_at, datetime):
                        logger.warning(f"Некорректный тип expires_at для ключа {cache_key}: {type(expires_at)}")
                        del self.memory_cache[cache_key]
                        return None
                    
                    # Возвращаем данные без проверки даты
                    logger.info(f"Persistent кэш-попадание для этапа {stage}")
                    return cache_entry["data"]
                except Exception as e:
                    logger.warning(f"Ошибка проверки expires_at для ключа {cache_key}: {e}")
                    del self.memory_cache[cache_key]
                    return None
            
            return None
            
        except Exception as e:
            logger.exception(f"Ошибка получения из кэша: {e}")  # Критическая ошибка
            return None
    
    def set(self, text: str, stage: str, data: Any) -> bool:
        """Сохранение данных в кэш"""
        if not self.cache_config.enabled:
            return False
        
        try:
            cache_key = self._generate_cache_key(text, stage)
            
            # Проверяем, является ли data Pydantic моделью
            if hasattr(data, 'dict'):
                # Если это Pydantic модель, используем метод dict()
                serialized_data = data.dict()
            elif isinstance(data, dict):
                # Если это уже словарь
                serialized_data = data
            else:
                # Для других типов данных
                serialized_data = data
            
            json_data = json.dumps(serialized_data, ensure_ascii=False, cls=CustomJSONEncoder)
            
            # Сначала пробуем Redis
            if self.redis_client:
                # Создаем расширенные данные с именем этапа для Redis
                redis_data = {
                    "data": serialized_data,
                    "stage": stage
                }
                redis_json = json.dumps(redis_data, ensure_ascii=False, cls=CustomJSONEncoder)
                
                self.redis_client.setex(
                    cache_key,
                    self.cache_config.ttl,
                    redis_json
                )
                logger.info(f"Данные сохранены в Redis кэш для этапа {stage}")
            
            # Всегда сохраняем в persistent in-memory кэш как fallback
            expires_at = datetime.now() + timedelta(seconds=self.cache_config.ttl)
            self.memory_cache[cache_key] = {
                "data": serialized_data,
                "expires_at": expires_at,
                "stage": stage  # Добавляем имя этапа для удобства чтения
            }
            logger.info(f"Данные сохранены в persistent кэш для этапа {stage}")
            
            # Автоматически сохраняем на диск
            self._save_persistent_cache()
            
            return True
            
        except Exception as e:
            logger.exception(f"Ошибка сохранения в кэш: {e}")  # Критическая ошибка
            return False
    
    def delete(self, text: str, stage: str) -> bool:
        """Удаление данных из кэша"""
        if not self.cache_config.enabled or not self.redis_client:
            return False
        
        try:
            cache_key = self._generate_cache_key(text, stage)
            self.redis_client.delete(cache_key)
            logger.info(f"Данные удалены из кэша для этапа {stage}")
            return True
            
        except Exception as e:
            logger.error(f"Ошибка удаления из кэша: {e}")
            return False
    
    def clear(self) -> bool:
        """Очистка всего кэша"""
        if not self.cache_config.enabled:
            return False
        
        success = True
        
        try:
            # Очистка Redis кэша
            if self.redis_client:
                self.redis_client.flushdb()
                logger.info("Redis кэш очищен")
        except Exception as e:
            logger.error(f"Ошибка очистки Redis кэша: {e}")
            success = False
        
        try:
            # Очистка persistent in-memory кэша
            self.memory_cache.clear()
            self._save_persistent_cache()
            logger.info("Persistent кэш очищен")
        except Exception as e:
            logger.error(f"Ошибка очистки persistent кэша: {e}")
            success = False
        
        return success
    
    def clear_memory_cache(self) -> bool:
        """Очистка только persistent in-memory кэша"""
        try:
            self.memory_cache.clear()
            self._save_persistent_cache()
            logger.info("Persistent in-memory кэш очищен")
            return True
        except Exception as e:
            logger.error(f"Ошибка очистки persistent кэша: {e}")
            return False
    
    def force_save(self) -> bool:
        """Принудительное сохранение кэша на диск"""
        try:
            self._save_persistent_cache()
            logger.info("Persistent кэш принудительно сохранен")
            return True
        except Exception as e:
            logger.error(f"Ошибка принудительного сохранения кэша: {e}")
            return False
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Получение детальной информации о кэше"""
        stats = self.get_stats()
        stats.update({
            "cache_file_path": str(self.cache_file.absolute()),
            "cache_file_size": self.cache_file.stat().st_size if self.cache_file.exists() else 0,
            "memory_entries": len(self.memory_cache),
            "oldest_entry": None,
            "newest_entry": None
        })
        
        if self.memory_cache:
            try:
                timestamps = []
                for entry in self.memory_cache.values():
                    expires_at = entry["expires_at"]
                    if isinstance(expires_at, str):
                        expires_at = datetime.fromisoformat(expires_at)
                    elif isinstance(expires_at, datetime):
                        timestamps.append(expires_at)
                    else:
                        logger.warning(f"Некорректный тип expires_at в get_cache_info: {type(expires_at)}")
                        continue
                
                if timestamps:
                    stats["oldest_entry"] = min(timestamps).isoformat()
                    stats["newest_entry"] = max(timestamps).isoformat()
            except Exception as e:
                logger.warning(f"Ошибка получения информации о временных метках: {e}")
        
        return stats
    
    def get_stats(self) -> Dict[str, Any]:
        """Получение статистики кэша"""
        if not self.cache_config.enabled:
            return {"enabled": False}
        
        stats = {
            "enabled": True,
            "redis_connected": self.redis_client is not None,
            "memory_cache_size": len(self.memory_cache)
        }
        
        try:
            if self.redis_client:
                info = self.redis_client.info()
                stats.update({
                    "connected_clients": info.get("connected_clients", 0),
                    "used_memory_human": info.get("used_memory_human", "0B"),
                    "keyspace_hits": info.get("keyspace_hits", 0),
                    "keyspace_misses": info.get("keyspace_misses", 0)
                })
            else:
                stats["redis_error"] = "Redis недоступен, используется in-memory кэш"
                
        except Exception as e:
            logger.error(f"Ошибка получения статистики кэша: {e}")
            stats["redis_error"] = str(e)
        
        return stats

    def is_working(self) -> bool:
        """Проверка работоспособности кэша"""
        if not self.cache_config.enabled:
            return False
        
        # Проверяем Redis
        if self.redis_client:
            try:
                self.redis_client.ping()
                return True
            except Exception:
                pass
        
        # Проверяем persistent кэш
        try:
            # Проверяем, можем ли мы читать и писать в файл кэша
            test_key = "_test_working"
            test_data = {"test": "data"}
            self.set(test_key, "test", test_data)
            retrieved = self.get(test_key, "test")
            if retrieved == test_data:
                # Удаляем тестовую запись
                self._remove_from_memory(test_key)
                return True
        except Exception:
            pass
        
        return False


    
    def _remove_from_memory(self, cache_key: str):
        """Удаление записи из memory кэша"""
        if cache_key in self.memory_cache:
            del self.memory_cache[cache_key]
    
    def shutdown(self):
        """Graceful shutdown - сохранение кэша перед завершением"""
        try:
            logger.info("Сохранение persistent кэша перед завершением...")
            self._save_persistent_cache()
            logger.info("Persistent кэш успешно сохранен")
        except Exception as e:
            logger.error(f"Ошибка сохранения кэша при завершении: {e}")
    
    @classmethod
    def reset_singleton(cls):
        """Сброс синглтона (для тестов)"""
        cls._instance = None
        cls._initialized = False
    
    def __del__(self):
        """Деструктор - автоматическое сохранение при удалении объекта"""
        try:
            self.shutdown()
        except:
            pass  # Игнорируем ошибки в деструкторе


# Глобальный экземпляр менеджера кэша
cache_manager = CacheManager()

# Регистрируем обработчик для graceful shutdown
import atexit
atexit.register(cache_manager.shutdown) 

"""
Базовый класс для этапов обработки фрагментов
"""

import sys
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Optional
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import FragmentProcessingStage, FragmentProcessingState


class BaseFragmentStage(ABC):
    """Базовый класс для этапов обработки фрагментов"""
    
    def __init__(self, stage_name: FragmentProcessingStage):
        self.stage_name = stage_name
        self.enabled = True
        logger.info(f"Инициализирован этап фрагмента: {stage_name}")
    
    def set_enabled(self, enabled: bool):
        """Включить/отключить этап"""
        self.enabled = enabled
        logger.info(f"Этап фрагмента {self.stage_name} {'включен' if enabled else 'отключен'}")
    
    def is_enabled(self) -> bool:
        """Проверить, включен ли этап"""
        return self.enabled
    
    @abstractmethod
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Обработать фрагмент"""
        pass
    
    def _log_stage_start(self, state: FragmentProcessingState):
        """Логирование начала этапа"""
        logger.info(f"🚀 ВХОД в этап {self.stage_name} для фрагмента {state.fragment_id}")
        logger.info(f"Тема фрагмента: {state.topic}")
        logger.info(f"Длина контента: {len(state.content)} символов")
    
    def _log_stage_end(self, state: FragmentProcessingState, success: bool = True):
        """Логирование завершения этапа"""
        status = "✅ УСПЕШНО" if success else "❌ С ОШИБКОЙ"
        logger.info(f"{status} ВЫХОД из этапа {self.stage_name} для фрагмента {state.fragment_id}")
    
    def _handle_error(self, state: FragmentProcessingState, error: Exception, error_msg: str = None):
        """Обработка ошибки этапа"""
        if error_msg is None:
            error_msg = f"Ошибка в этапе {self.stage_name}: {str(error)}"
        
        logger.exception(error_msg)
        state.errors.append(error_msg)
        state.is_completed = False
        self._log_stage_end(state, success=False)
    
    def _save_to_cache(self, state: FragmentProcessingState, cache_key: str, data: any):
        """Сохранение результата в кэш"""
        try:
            from cache.manager import cache_manager
            # cache_key содержит полный ключ вида "stage_name:document_id:global_fragment_number"
            # Разделяем его на stage_name и остальную часть
            if ":" in cache_key:
                parts = cache_key.split(":", 2)
                if len(parts) >= 3:
                    stage_name, document_id, global_fragment_number = parts
                    # Создаем стабильный ключ из document_id и global_fragment_number
                    stable_key = f"doc_{document_id}_frag_{global_fragment_number}"
                    # Добавляем global_fragment_number для удобства разработчика
                    # Преобразуем data в словарь, если это Pydantic модель
                    if hasattr(data, 'dict'):
                        data_dict = data.dict()
                    elif hasattr(data, 'model_dump'):
                        data_dict = data.model_dump()
                    else:
                        data_dict = data
                    
                    cache_data = {
                        **data_dict,
                        "global_fragment_number": getattr(state, 'global_fragment_number', state.fragment_number),
                        "document_id": state.document_id,
                        "fragment_number": state.fragment_number
                    }
                    cache_manager.set(stable_key, stage_name, cache_data)
                else:
                    # Fallback для старых ключей
                    stage_name, fragment_id = parts
                    # Преобразуем data в словарь, если это Pydantic модель
                    if hasattr(data, 'dict'):
                        data_dict = data.dict()
                    elif hasattr(data, 'model_dump'):
                        data_dict = data.model_dump()
                    else:
                        data_dict = data
                    
                    cache_data = {
                        **data_dict,
                        "global_fragment_number": getattr(state, 'global_fragment_number', state.fragment_number),
                        "document_id": state.document_id,
                        "fragment_number": state.fragment_number
                    }
                    cache_manager.set(f"fragment_{fragment_id}", stage_name, cache_data)
            else:
                # Fallback для старых ключей
                # Преобразуем data в словарь, если это Pydantic модель
                if hasattr(data, 'dict'):
                    data_dict = data.dict()
                elif hasattr(data, 'model_dump'):
                    data_dict = data.model_dump()
                else:
                    data_dict = data
                cache_manager.set(state.content, cache_key, data_dict)
            state.cache_key = cache_key
            logger.info(f"Результат этапа {self.stage_name} сохранен в кэш")
        except Exception as e:
            error_msg = f"Ошибка сохранения в кэш для этапа {self.stage_name}: {e}"
            logger.exception(error_msg)
            state.errors.append(error_msg)
    
    def _load_from_cache(self, state: FragmentProcessingState, cache_key: str, ignore_force_restart: bool = False) -> Optional[any]:
        """Загрузка результата из кэша
        
        Args:
            state: Состояние обработки фрагмента
            cache_key: Ключ кэша
            ignore_force_restart: Если True, игнорирует флаг force_restart (для загрузки предыдущих этапов)
        """
        # Проверяем флаг force_restart - если он установлен, игнорируем кэш (только для текущего этапа)
        if state.force_restart and not ignore_force_restart:
            logger.info(f"🔄 Флаг force_restart=True, игнорируем кэш для этапа {self.stage_name}")
            return None
            
        try:
            from cache.manager import cache_manager
            # cache_key содержит полный ключ вида "stage_name:document_id:global_fragment_number"
            # Разделяем его на stage_name и остальную часть
            if ":" in cache_key:
                parts = cache_key.split(":", 2)
                if len(parts) >= 3:
                    stage_name, document_id, global_fragment_number = parts
                    # Создаем стабильный ключ из document_id и global_fragment_number
                    stable_key = f"doc_{document_id}_frag_{global_fragment_number}"
                    # Используем стабильный ключ для поиска
                    cached_data = cache_manager.get(stable_key, stage_name)
                    
                    if cached_data:
                        # Удаляем служебные поля, которые мы добавили для удобства разработчика
                        result_data = {k: v for k, v in cached_data.items() 
                                     if k not in ['global_fragment_number', 'document_id', 'fragment_number']}
                        logger.debug(f"Результат этапа {self.stage_name} загружен из кэша")
                        return result_data
                else:
                    # Fallback для старых ключей
                    stage_name, fragment_id = parts
                    cached_data = cache_manager.get(f"fragment_{fragment_id}", stage_name)
                    if cached_data:
                        result_data = {k: v for k, v in cached_data.items() 
                                     if k not in ['global_fragment_number', 'document_id', 'fragment_number']}
                        logger.debug(f"Результат этапа {self.stage_name} загружен из кэша")
                        return result_data
            else:
                # Fallback для старых ключей
                cached_data = cache_manager.get(state.content, cache_key)
                if cached_data:
                    logger.info(f"Результат этапа {self.stage_name} загружен из кэша")
                    return cached_data
        except Exception as e:
            logger.warning(f"Ошибка загрузки из кэша для этапа {self.stage_name}: {e}")
        return None
    
    def _check_and_set_force_restart(self, state: FragmentProcessingState) -> bool:
        """Проверить конфигурацию force_restart_from_stage и установить флаг force_restart"""
        # Если флаг уже установлен, просто возвращаем его значение
        if state.force_restart:
            return True
            
        try:
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            
            # Если force_restart_from_stage установлен, устанавливаем флаг
            if force_restart_from_stage:
                state.force_restart = True
                logger.info(f"🔄 Установлен флаг force_restart=True для этапа {self.stage_name} (force_restart_from_stage={force_restart_from_stage})")
                return True
            
            return False
            
        except Exception as e:
            logger.warning(f"Ошибка при проверке force_restart: {e}")
            return False

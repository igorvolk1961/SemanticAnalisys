"""
Модели данных для Document Processing Pipeline
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum
import sys
from pathlib import Path

# Импортируем модели фрагментов
from fragment_models.fragment_state import FragmentState, FragmentProcessingResult
from fragment_models.fragment_processing_stages import FragmentProcessingState


class ProcessingStage(str, Enum):
    """Этапы обработки документа"""
    STARTED = "started"
    CACHE_CHECK = "cache_check"
    STRUCTURE_EXTRACTION = "structure_extraction"
    LINGUISTIC_ANALYSIS = "linguistic_analysis"
    SEMANTIC_ROLES = "semantic_roles"
    TOPIC_FRAGMENTATION = "topic_fragmentation"
    LLM_PROCESSING = "llm_processing"
    COMPLETED = "completed"
    ERROR = "error"


class BackendType(str, Enum):
    """Типы бэкендов"""
    VLLM = "vllm"
    OLLAMA = "ollama"
    LLAMACPP = "llamacpp"


class DocumentState(BaseModel):
    """Состояние документа в пайплайне"""
    
    # Основные данные
    document_id: str = Field(..., description="Уникальный ID документа")
    text: str = Field(..., description="Исходный текст документа")
    
    # Результаты этапов обработки
    structure: Optional[Dict[str, Any]] = Field(None, description="Структурированные данные")
    topic_fragments: Optional[Dict[str, Any]] = Field(None, description="Тематические фрагменты")
    
    # Результаты обработки фрагментов
    fragment_processing_result: Optional[FragmentProcessingResult] = Field(None, description="Результат обработки всех фрагментов")
    
    # Обратная совместимость (deprecated)
    linguistic_analysis: Optional[Dict[str, Any]] = Field(None, description="Лингвистический анализ (deprecated, используйте fragment_processing_result)")
    semantic_roles: Optional[Dict[str, Any]] = Field(None, description="Семантические роли (deprecated, используйте fragment_processing_result)")
    llm_results: Optional[Dict[str, Any]] = Field(None, description="Результаты LLM обработки (deprecated, используйте fragment_processing_result)")
    
    # Метаданные
    processing_stage: ProcessingStage = Field(ProcessingStage.STARTED, description="Текущий этап обработки")
    errors: List[str] = Field(default_factory=list, description="Ошибки обработки")
    cache_key: Optional[str] = Field(None, description="Ключ кэша")
    cached_result: Optional[Dict[str, Any]] = Field(None, description="Кэшированный результат")
    
    # Флаги для условной логики
    needs_llm: bool = Field(False, description="Требуется ли LLM обработка")
    is_completed: bool = Field(False, description="Завершена ли обработка")
    
    # Временные метки
    created_at: datetime = Field(default_factory=datetime.now, description="Время создания")
    updated_at: datetime = Field(default_factory=datetime.now, description="Время последнего обновления")


class ProcessingRequest(BaseModel):
    """Запрос на обработку документа"""
    text: str = Field(..., description="Текст для обработки")
    document_id: Optional[str] = Field(None, description="ID документа (генерируется автоматически)")
    backend_type: Optional[BackendType] = Field(None, description="Тип бэкенда")
    use_cache: bool = Field(True, description="Использовать ли кэш")


class ProcessingResponse(BaseModel):
    """Ответ с результатами обработки"""
    document_id: str = Field(..., description="ID документа")
    status: str = Field(..., description="Статус обработки")
    result: Optional[Dict[str, Any]] = Field(None, description="Результат обработки")
    errors: List[str] = Field(default_factory=list, description="Ошибки")
    processing_time: Optional[float] = Field(None, description="Время обработки в секундах")
    cache_hit: bool = Field(False, description="Попадание в кэш")


class BackendConfig(BaseModel):
    """Конфигурация бэкенда"""
    type: BackendType = Field(..., description="Тип бэкенда")
    base_url: Optional[str] = Field(None, description="URL бэкенда")
    model: Optional[str] = Field(None, description="Модель")
    timeout: int = Field(300, description="Таймаут в секундах")
    max_retries: int = Field(3, description="Максимальное количество повторов")
    
    # SSH tunnel configuration
    remote_host: Optional[str] = Field(None, description="Удаленный хост для SSH-туннеля")
    remote_port: Optional[int] = Field(None, ge=1, le=65535, description="Удаленный порт для SSH-туннеля")
    ssh_user: Optional[str] = Field(None, description="Пользователь SSH")
    ssh_password: Optional[str] = Field(None, description="Пароль SSH")
    vllm_port: Optional[int] = Field(None, ge=1, le=65535, description="Порт vLLM на удаленном сервере")
    
    # Tunnel timeouts
    pre_password_delay: int = Field(4, ge=1, description="Задержка перед вводом пароля")
    post_password_delay: int = Field(10, ge=1, description="Задержка после ввода пароля")
    connection_timeout: int = Field(5, ge=1, description="Таймаут подключения к туннелю")
    retry_delay: int = Field(3, ge=1, description="Задержка между попытками подключения")
    max_attempts: int = Field(5, ge=1, description="Максимальное количество попыток подключения")


class CacheConfig(BaseModel):
    """Конфигурация кэша"""
    enabled: bool = Field(True, description="Включен ли кэш")
    redis_host: str = Field("localhost", description="Хост Redis")
    redis_port: int = Field(6379, description="Порт Redis")
    redis_db: int = Field(0, description="База данных Redis")
    ttl: int = Field(3600, description="Время жизни кэша в секундах")


class PipelineConfig(BaseModel):
    """Конфигурация пайплайна"""
    stages: Dict[str, bool] = Field(..., description="Включенные этапы")
    fragment_stages: Dict[str, bool] = Field(default_factory=dict, description="Этапы обработки фрагментов")
    batch_size: int = Field(10, description="Размер батча")
    max_workers: int = Field(4, description="Максимальное количество воркеров")
    timeout: int = Field(300, description="Таймаут обработки в секундах") 
"""
Модели для состояния фрагмента
"""

from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field
from datetime import datetime


class FragmentState(BaseModel):
    """Состояние отдельного фрагмента"""
    
    # Идентификаторы
    fragment_id: str = Field(..., description="Уникальный идентификатор фрагмента")
    document_id: str = Field(..., description="Идентификатор документа")
    fragment_number: int = Field(..., description="Номер фрагмента")
    
    # Содержимое фрагмента
    topic: str = Field(..., description="Тема фрагмента")
    content: str = Field(..., description="Содержимое фрагмента")
    
    # Результаты обработки
    linguistic_analysis: Optional[Dict[str, Any]] = Field(None, description="Лингвистический анализ")
    semantic_roles: Optional[Dict[str, Any]] = Field(None, description="Семантические роли")
    llm_results: Optional[Dict[str, Any]] = Field(None, description="LLM результаты")
    
    # Метаданные
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    errors: List[str] = Field(default_factory=list)
    is_completed: bool = Field(default=False)
    
    # Кэш
    cache_key: Optional[str] = Field(None, description="Ключ кэша для фрагмента")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class FragmentProcessingResult(BaseModel):
    """Результат обработки всех фрагментов"""
    
    document_id: str = Field(..., description="Идентификатор документа")
    fragments: List[Any] = Field(..., description="Обработанные фрагменты (FragmentState или FragmentProcessingState)")
    total_fragments: int = Field(..., description="Общее количество фрагментов")
    processed_fragments: int = Field(..., description="Количество обработанных фрагментов")
    failed_fragments: int = Field(..., description="Количество фрагментов с ошибками")
    
    # Метаданные
    created_at: datetime = Field(default_factory=datetime.now)
    processing_time: Optional[float] = Field(None, description="Время обработки в секундах")
    errors: List[str] = Field(default_factory=list)
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

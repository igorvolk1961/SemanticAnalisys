"""
Тесты для пайплайна обработки документов
"""

import pytest
import asyncio
from pathlib import Path

# Добавляем путь к модулям
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models import DocumentState, ProcessingStage
from src.pipeline.graph import pipeline
from src.cache.manager import cache_manager


class TestDocumentProcessingPipeline:
    """Тесты для пайплайна обработки документов"""
    
    @pytest.fixture
    def sample_text(self):
        """Образец текста для тестирования"""
        return """
        1. Введение
        В данном документе рассматриваются основные принципы работы системы.
        
        1.1. Основные понятия
        Система - это совокупность взаимосвязанных элементов.
        
        2. Основная часть
        2.1. Архитектура системы
        Система состоит из нескольких модулей.
        """
    
    @pytest.mark.asyncio
    async def test_pipeline_initialization(self):
        """Тест инициализации пайплайна"""
        assert pipeline is not None
        assert pipeline.graph is not None
        
        stats = pipeline.get_stats()
        assert "stages" in stats
        assert "enabled_stages" in stats
        assert "disabled_stages" in stats
    
    @pytest.mark.asyncio
    async def test_document_processing(self, sample_text):
        """Тест обработки документа"""
        # Очищаем кэш перед тестом
        cache_manager.clear()
        
        # Обработка документа
        result = await pipeline.process_document(sample_text, "test-doc-1")
        
        # Проверяем результат
        assert isinstance(result, DocumentState)
        assert result.document_id == "test-doc-1"
        assert result.text == sample_text
        assert result.processing_stage in [
            ProcessingStage.COMPLETED,
            ProcessingStage.LLM_PROCESSING,
            ProcessingStage.ERROR
        ]
        
        # Проверяем наличие результатов
        assert result.structure is not None
        assert result.linguistic_analysis is not None
        assert result.semantic_roles is not None
    
    @pytest.mark.asyncio
    async def test_cache_functionality(self, sample_text):
        """Тест функциональности кэша"""
        # Очищаем кэш
        cache_manager.clear()
        
        # Первая обработка
        result1 = await pipeline.process_document(sample_text, "test-doc-2")
        
        # Вторая обработка (должна использовать кэш)
        result2 = await pipeline.process_document(sample_text, "test-doc-3")
        
        # Проверяем, что результаты похожи
        assert result1.structure is not None
        assert result2.structure is not None
    
    @pytest.mark.asyncio
    async def test_error_handling(self):
        """Тест обработки ошибок"""
        # Обработка пустого текста
        result = await pipeline.process_document("", "test-doc-error")
        
        # Проверяем, что ошибка обработана
        assert isinstance(result, DocumentState)
        assert result.document_id == "test-doc-error"
    
    def test_stage_configuration(self):
        """Тест конфигурации этапов"""
        # Проверяем, что этапы можно включать/отключать
        pipeline.update_stage_config("structure_extraction", False)
        
        stats = pipeline.get_stats()
        assert "structure_extraction" in stats["disabled_stages"]
        
        # Включаем обратно
        pipeline.update_stage_config("structure_extraction", True)
        
        stats = pipeline.get_stats()
        assert "structure_extraction" in stats["enabled_stages"]


class TestCacheManager:
    """Тесты для менеджера кэша"""
    
    def test_cache_operations(self):
        """Тест операций кэша"""
        # Очищаем кэш
        cache_manager.clear()
        
        # Тестовые данные
        test_text = "Тестовый текст"
        test_stage = "test_stage"
        test_data = {"result": "test"}
        
        # Сохранение в кэш
        success = cache_manager.set(test_text, test_stage, test_data)
        assert success
        
        # Получение из кэша
        cached_data = cache_manager.get(test_text, test_stage)
        assert cached_data is not None
        assert cached_data["result"] == "test"
    
    def test_cache_stats(self):
        """Тест статистики кэша"""
        stats = cache_manager.get_stats()
        assert "enabled" in stats


if __name__ == "__main__":
    pytest.main([__file__]) 
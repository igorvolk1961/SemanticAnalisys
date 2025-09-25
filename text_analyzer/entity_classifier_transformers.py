"""
Альтернативный бэкенд для классификации сущностей с использованием Hugging Face Transformers
"""

import time
from typing import List, Tuple, Dict, Union
from transformers import pipeline
import numpy as np

from config import ENTITY_CLASSIFIER_CONFIG


class EntityClassifierTransformers:
    """
    Классификатор сущностей с использованием Hugging Face Transformers pipeline
    """
    
    def __init__(
        self,
        model_name: str = None,
        categories: List[str] = None,
        device: str = None
    ):
        """
        Инициализация классификатора сущностей
        
        Args:
            model_name: Название модели для классификации
            categories: Список категорий для классификации
            device: Устройство для вычислений ('cpu', 'cuda', 'mps')
        """
        # Загружаем конфигурацию
        self.config = ENTITY_CLASSIFIER_CONFIG
        
        # Настройки модели
        self.model_name = model_name or self.config["model_settings"]["model_name"]
        self.categories = categories or self.config["classification_settings"]["categories"]
        
        # Загружаем шаблоны категорий
        self.category_templates = self.config.get("category_templates", {})
        
        # Определяем устройство
        if device is None:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        
        # Ленивая загрузка модели - инициализируем как None
        self.classifier = None
        self._model_loaded = False
        
        print(f"📋 Категории: {', '.join(self.categories)}")
        if self.category_templates:
            print(f"📝 Загружены шаблоны для {len(self.category_templates)} категорий")
    
    def _load_model(self):
        """Ленивая загрузка модели при первом использовании"""
        if not self._model_loaded:
            print(f"🔄 Загружаем модель {self.model_name} на {self.device}...")
            
            try:
                self.classifier = pipeline(
                    "zero-shot-classification",
                    model=self.model_name,
                    device=self.device
                )
                self._model_loaded = True
                print(f"✅ Модель {self.model_name} успешно загружена")
            except Exception as e:
                print(f"❌ Ошибка загрузки модели: {e}")
                raise
    
    def classify_entities(
        self, 
        entities: List[str], 
        entity_types: List[str] = None,
        top_n: int = None
    ) -> List[List[Tuple[str, float]]]:
        """
        Классифицирует список сущностей по категориям
        
        Args:
            entities: Список сущностей для классификации
            entity_types: Список типов сущностей (игнорируется в этой реализации)
            top_n: Количество топ-категорий для возврата
            
        Returns:
            List[List[Tuple[str, float]]]: Для каждой сущности - список кортежей (категория, оценка)
        """
        # Загружаем модель при первом использовании
        self._load_model()
        
        # Используем значение из конфига по умолчанию
        if top_n is None:
            top_n = self.config["classification_settings"]["default_top_n"]
        
        results = []
        
        for entity in entities:
            try:
                # Классифицируем сущность
                result = self.classifier(entity, self.categories)
                
                # Извлекаем результаты
                labels = result['labels']
                scores = result['scores']
                
                # Создаем список кортежей (категория, оценка)
                category_scores = list(zip(labels, scores))
                
                # Ограничиваем количество возвращаемых категорий
                if top_n is not None:
                    category_scores = category_scores[:top_n]
                
                results.append(category_scores)
                
            except Exception as e:
                print(f"❌ Ошибка классификации сущности '{entity}': {e}")
                # Возвращаем пустой результат в случае ошибки
                results.append([])
        
        return results
    
    def classify_entity(self, entity: str) -> dict:
        """
        Классифицирует одну сущность и возвращает результат в виде словаря
        
        Args:
            entity: Сущность для классификации
            
        Returns:
            dict: Словарь с результатами классификации {'category': str, 'confidence': float}
        """
        # Загружаем модель при первом использовании
        self._load_model()
        
        # Классифицируем сущность
        results = self.classify_entities([entity])
        
        if results and results[0]:
            top_category, confidence = results[0][0]
            return {
                'category': top_category,
                'confidence': confidence
            }
        else:
            return {
                'category': 'другое',
                'confidence': 0.0
            }
    
    def batch_classify_entities(
        self, 
        entities: List[str], 
        batch_size: int = 8
    ) -> List[List[Tuple[str, float]]]:
        """
        Пакетная классификация сущностей для повышения производительности
        
        Args:
            entities: Список сущностей для классификации
            batch_size: Размер пакета
            
        Returns:
            List[List[Tuple[str, float]]]: Результаты классификации
        """
        # Загружаем модель при первом использовании
        self._load_model()
        
        results = []
        
        # Обрабатываем сущности пакетами
        for i in range(0, len(entities), batch_size):
            batch = entities[i:i + batch_size]
            
            try:
                # Классифицируем пакет
                batch_results = self.classifier(batch, self.categories)
                
                # Обрабатываем результаты пакета
                for result in batch_results:
                    labels = result['labels']
                    scores = result['scores']
                    category_scores = list(zip(labels, scores))
                    results.append(category_scores)
                    
            except Exception as e:
                print(f"❌ Ошибка пакетной классификации: {e}")
                # Добавляем пустые результаты для неудачного пакета
                results.extend([[] for _ in batch])
        
        return results
    
    def get_model_info(self) -> Dict[str, str]:
        """
        Возвращает информацию о модели
        
        Returns:
            Dict[str, str]: Информация о модели
        """
        return {
            'model_name': self.model_name,
            'device': self.device,
            'categories_count': len(self.categories),
            'categories': self.categories
        }


def test_transformers_classifier():
    """Тест классификатора с использованием Transformers"""
    
    print("🧪 Тестирование классификатора Transformers...")
    print("=" * 60)
    
    # Инициализируем классификатор
    classifier = EntityClassifierTransformers()
    
    # Тестовые сущности
    test_entities = [
        ("Пользователь", "персона"),
        ("Администратор", "персона"),
        ("клиентов", "персона"),
        ("Сервер", "оборудование"),
        ("Сеть", "оборудование"),
        ("обработку", "действие"),
        ("данные", "другое"),
        ("файлы", "другое"),
        ("Система", "другое")
    ]
    
    print("📋 Результаты классификации:")
    print("-" * 60)
    
    correct = 0
    total = len(test_entities)
    
    for entity, expected_category in test_entities:
        try:
            # Классифицируем сущность
            result = classifier.classify_entity(entity)
            predicted_category = result['category']
            confidence = result['confidence']
            
            # Проверяем результат
            is_correct = predicted_category == expected_category
            if is_correct:
                correct += 1
                status = "✅"
            else:
                status = "❌"
            
            print(f"{status} {entity:20} → {predicted_category:15} (ожидалось: {expected_category:15}) [{confidence:.3f}]")
            
        except Exception as e:
            print(f"❌ {entity:20} → ОШИБКА: {str(e)}")
    
    print("-" * 60)
    accuracy = (correct / total) * 100
    print(f"📊 Точность: {correct}/{total} ({accuracy:.1f}%)")
    
    # Показываем информацию о модели
    model_info = classifier.get_model_info()
    print(f"\n📊 Информация о модели:")
    print(f"   Модель: {model_info['model_name']}")
    print(f"   Устройство: {model_info['device']}")
    print(f"   Категорий: {model_info['categories_count']}")


if __name__ == "__main__":
    test_transformers_classifier() 
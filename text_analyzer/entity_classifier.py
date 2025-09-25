from typing import Dict, List
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.text_analyzer.entity_classifier_transformers import EntityClassifierTransformers
from src.utils.logger import setup_logger


class EntityClassifier:
    """Класс для zero-shot классификации сущностей"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация классификатора сущностей"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        # Ленивая инициализация классификатора
        self.classifier = None
        self._classifier_initialized = False
    
    def _initialize_classifier(self):
        """Ленивая инициализация классификатора при первом использовании"""
        if not self._classifier_initialized:
            try:
                self.classifier = EntityClassifierTransformers()
                self._classifier_initialized = True
                self.logger.info("Классификатор сущностей успешно инициализирован")
            except Exception as e:
                self.logger.error(f"Не удалось инициализировать классификатор сущностей: {e}")
                raise RuntimeError(f"Критическая ошибка: не удалось инициализировать классификатор сущностей: {e}")
    
    def classify_entities(self, tokens: Dict) -> Dict:
        """
        Классифицирует токены-существительные без NER и без признака is_gerund
        
        Args:
            tokens: Словарь токенов
            
        Returns:
            Dict с результатами классификации
        """
        self.logger.info("=== Zero-shot классификация сущностей ===")
        
        # Инициализируем классификатор при первом использовании
        self._initialize_classifier()
        
        classification_results = {
            'tokens_classified': 0,
            'classified_tokens': [],
            'classification_statistics': {}
        }
        
        if not self.classifier:
            self.logger.warning("Классификатор недоступен, пропускаем классификацию")
            return classification_results
        
        # Фильтруем токены-существительные без NER и без герундиев
        noun_tokens = []
        for token_id, token_data in tokens.items():
            if (token_data.get('morph', {}).get('pos') == 'NOUN' and 
                not token_data.get('ner_category') and
                not token_data.get('is_gerund', False)):
                noun_tokens.append((token_id, token_data))
        
        self.logger.debug(f"Найдено существительных для классификации: {len(noun_tokens)}")
        
        if not noun_tokens:
            self.logger.info("Нет токенов для классификации")
            return classification_results
        
        # Группируем токены для batch обработки
        batch_size = 20
        for i in range(0, len(noun_tokens), batch_size):
            batch = noun_tokens[i:i + batch_size]
            
            try:
                # Подготавливаем данные для классификации
                texts = [token_data['text'] for _, token_data in batch]
                lemmas = [token_data.get('morph', {}).get('lemma', token_data['text']) for _, token_data in batch]
                
                # Классифицируем с помощью лемм (более стабильно)
                results = self.classifier.classify_entities(lemmas, top_n=1)
                
                # Применяем результаты
                for (token_id, token_data), result in zip(batch, results):
                    if result and result[0]:
                        category, confidence = result[0][0]
                        
                        # Проверяем, что это не действие
                        if category != 'action':
                            # Записываем категорию в токен
                            token_data['entity_category'] = category
                            token_data['entity_confidence'] = confidence
                            token_data['entity_source'] = 'classifier'
                            
                            classification_results['tokens_classified'] += 1
                            classification_results['classified_tokens'].append({
                                'token_id': token_id,
                                'text': token_data['text'],
                                'category': category,
                                'confidence': confidence
                            })
                            
                            # Обновляем статистику
                            if category not in classification_results['classification_statistics']:
                                classification_results['classification_statistics'][category] = 0
                            classification_results['classification_statistics'][category] += 1
                            
                            self.logger.debug(f"Классифицирован токен: '{token_data['text']}' -> '{category}' (confidence: {confidence:.4f})")
                
            except Exception as e:
                self.logger.warning(f"Ошибка при классификации batch: {e}")
        
        self.logger.info(f"Классификация завершена. Классифицировано токенов: {classification_results['tokens_classified']}")
        
        return classification_results 
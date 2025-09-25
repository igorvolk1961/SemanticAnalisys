from typing import Dict, List
from slovnet import NER
from navec import Navec
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG, NER_TO_READABLE_MAPPING
from src.utils.logger import setup_logger
from src.text_analyzer.model_manager import ModelManager


class NerAnalyzer:
    """Класс для анализа именованных сущностей (NER)"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация NER анализатора"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        self.model_manager = ModelManager()
    
    def analyze_ner_for_tokens(self, tokens: Dict, sentences: Dict) -> Dict:
        """
        Анализирует NER для всех токенов и присваивает категории
        
        Args:
            tokens: Словарь токенов
            sentences: Словарь предложений
            
        Returns:
            Dict с результатами NER анализа
        """
        self.logger.info("=== Анализ NER для токенов ===")
        
        ner_results = {
            'ner_annotations': [],
            'tokens_with_ner': 0,
            'ner_statistics': {}
        }
        
        # Группируем токены по предложениям
        for sentence_id, sentence_data in sentences.items():
            sentence_tokens = [tokens[token_id] for token_id in sentence_data['token_ids']]
            sentence_text = ' '.join([t['text'] for t in sentence_tokens])
            
            self.logger.debug(f"Анализируем NER для предложения: {sentence_text}")
            
            try:
                # Запускаем NER на предложении
                ner_markup_iter = self.model_manager.get_ner().map([sentence_text])
                
                for ner_markup in ner_markup_iter:
                    for span in ner_markup.spans:
                        span_text = sentence_text[span.start:span.stop]
                        readable_category = self._convert_ner_category_to_readable(span.type)
                        
                        # Находим токены, которые попадают в этот span
                        span_tokens = []
                        current_pos = 0
                        
                        for token in sentence_tokens:
                            token_start = current_pos
                            token_end = current_pos + len(token['text'])
                            
                            # Проверяем пересечение с span
                            if (token_start < span.stop and token_end > span.start):
                                span_tokens.append(token)
                                # Устанавливаем NER категорию в токен
                                token['ner_category'] = readable_category
                                token['ner_source'] = 'slovnet'
                                ner_results['tokens_with_ner'] += 1
                            
                            current_pos += len(token['text']) + 1  # +1 для пробела
                        
                        # Записываем результат NER
                        ner_annotation = {
                            'text': span_text,
                            'category': readable_category,
                            'start': span.start,
                            'stop': span.stop,
                            'token_ids': [t['id'] for t in span_tokens]
                        }
                        ner_results['ner_annotations'].append(ner_annotation)
                        
                        # Обновляем статистику
                        if readable_category not in ner_results['ner_statistics']:
                            ner_results['ner_statistics'][readable_category] = 0
                        ner_results['ner_statistics'][readable_category] += 1
                        
                        self.logger.debug(f"NER нашел: '{span_text}' -> '{readable_category}' (токены: {[t['text'] for t in span_tokens]})")
                
            except Exception as e:
                self.logger.warning(f"Ошибка при NER анализе предложения '{sentence_text}': {e}")
        
        self.logger.info(f"NER анализ завершен. Найдено аннотаций: {len(ner_results['ner_annotations'])}, токенов с NER: {ner_results['tokens_with_ner']}")
        
        return ner_results
    
    def _convert_ner_category_to_readable(self, ner_category: str) -> str:
        """
        Преобразует NER категории в понятные названия
        
        Args:
            ner_category: Категория от NER (PER, ORG, LOC, etc.)
            
        Returns:
            Понятное название категории
        """
        return NER_TO_READABLE_MAPPING.get(ner_category, ner_category) 
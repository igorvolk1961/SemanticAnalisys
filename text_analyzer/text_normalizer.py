import re
from typing import Dict, List
from src.utils.logger import setup_logger


class TextNormalizer:
    """Класс для нормализации текста"""
    
    def __init__(self):
        """Инициализация нормализатора текста"""
        self.logger = setup_logger(__name__)
        
        # Регулярные выражения для нормализации
        self.patterns = {
            'multiple_newlines': r'\n+',
            'multiple_spaces': r'\s+',
            'leading_trailing_spaces': r'^\s+|\s+$',
            'multiple_dots': r'\.{2,}',
            'multiple_commas': r',{2,}',
            'multiple_dashes': r'-{2,}',
            'spaces_before_punctuation': r'\s+([.,!?;:])',
            'spaces_after_punctuation': r'([.,!?;:])\s*([.,!?;:])',
            'quotes_normalization': r'["""'']',
            'dash_normalization': r'[–—]'
        }
    
    def normalize_text(self, text: str, options: Dict = None) -> str:
        """
        Нормализация текста с настраиваемыми опциями
        
        Args:
            text: Исходный текст
            options: Словарь с опциями нормализации:
                - remove_multiple_newlines: bool (по умолчанию True)
                - remove_multiple_spaces: bool (по умолчанию True)
                - normalize_punctuation: bool (по умолчанию True)
                - normalize_quotes: bool (по умолчанию True)
                - normalize_dashes: bool (по умолчанию True)
                - preserve_paragraphs: bool (по умолчанию False)
                
        Returns:
            Нормализованный текст
        """
        if not text or not text.strip():
            return text
        
        # Устанавливаем опции по умолчанию
        default_options = {
            'remove_multiple_newlines': True,
            'remove_multiple_spaces': True,
            'normalize_punctuation': True,
            'normalize_quotes': True,
            'normalize_dashes': True,
            'preserve_paragraphs': False
        }
        
        if options:
            default_options.update(options)
        
        normalized_text = text
        
        # Логируем исходный текст
        self.logger.debug(f"Исходный текст ({len(text)} символов): {text[:100]}{'...' if len(text) > 100 else ''}")
        
        # 1. Нормализация переносов строк
        if default_options['remove_multiple_newlines']:
            if default_options['preserve_paragraphs']:
                # Сохраняем параграфы, заменяя двойные переносы на одинарные
                normalized_text = re.sub(r'\n{3,}', '\n\n', normalized_text)
            else:
                # Заменяем все переносы строк на пробелы
                normalized_text = re.sub(self.patterns['multiple_newlines'], ' ', normalized_text)
        
        # 2. Нормализация пробелов
        if default_options['remove_multiple_spaces']:
            normalized_text = re.sub(self.patterns['multiple_spaces'], ' ', normalized_text)
        
        # 3. Нормализация пунктуации
        if default_options['normalize_punctuation']:
            # Убираем множественные точки
            normalized_text = re.sub(self.patterns['multiple_dots'], '...', normalized_text)
            # Убираем множественные запятые
            normalized_text = re.sub(self.patterns['multiple_commas'], ',', normalized_text)
            # Убираем множественные тире
            normalized_text = re.sub(self.patterns['multiple_dashes'], '--', normalized_text)
            # Убираем пробелы перед пунктуацией
            normalized_text = re.sub(self.patterns['spaces_before_punctuation'], r'\1', normalized_text)
            # Убираем множественную пунктуацию
            normalized_text = re.sub(self.patterns['spaces_after_punctuation'], r'\1', normalized_text)
        
        # 4. Нормализация кавычек
        if default_options['normalize_quotes']:
            normalized_text = re.sub(self.patterns['quotes_normalization'], '"', normalized_text)
        
        # 5. Нормализация тире
        if default_options['normalize_dashes']:
            normalized_text = re.sub(self.patterns['dash_normalization'], '-', normalized_text)
        
        # 6. Убираем лишние пробелы в начале и конце
        normalized_text = normalized_text.strip()
        
        # Логируем результат
        self.logger.debug(f"Нормализованный текст ({len(normalized_text)} символов): {normalized_text[:100]}{'...' if len(normalized_text) > 100 else ''}")
        
        return normalized_text
    
    def normalize_text_simple(self, text: str) -> str:
        """
        Простая нормализация текста (базовая функциональность)
        
        Args:
            text: Исходный текст
            
        Returns:
            Нормализованный текст
        """
        if not text or not text.strip():
            return text
        
        # Заменяем множественные переносы строк на одинарные пробелы
        text = re.sub(r'\n+', ' ', text)
        # Удаляем лишние пробелы
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def get_normalization_stats(self, original_text: str, normalized_text: str) -> Dict:
        """
        Возвращает статистику нормализации
        
        Args:
            original_text: Исходный текст
            normalized_text: Нормализованный текст
            
        Returns:
            Словарь со статистикой
        """
        stats = {
            'original_length': len(original_text),
            'normalized_length': len(normalized_text),
            'length_difference': len(original_text) - len(normalized_text),
            'compression_ratio': len(normalized_text) / len(original_text) if len(original_text) > 0 else 1.0,
            'newlines_removed': original_text.count('\n') - normalized_text.count('\n'),
            'spaces_normalized': len(re.findall(r'\s{2,}', original_text)),
            'text_changed': original_text != normalized_text
        }
        
        return stats
    
    def validate_normalization(self, original_text: str, normalized_text: str) -> Dict:
        """
        Валидация результатов нормализации
        
        Args:
            original_text: Исходный текст
            normalized_text: Нормализованный текст
            
        Returns:
            Словарь с результатами валидации
        """
        validation = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Проверяем, что текст не стал пустым
        if not normalized_text.strip():
            validation['is_valid'] = False
            validation['errors'].append("Нормализованный текст пустой")
        
        # Проверяем, что не потеряли слишком много символов
        if len(normalized_text) < len(original_text) * 0.5:
            validation['warnings'].append("Возможно, потеряно слишком много символов при нормализации")
        
        # Проверяем, что не осталось множественных пробелов
        if re.search(r'\s{2,}', normalized_text):
            validation['warnings'].append("В нормализованном тексте остались множественные пробелы")
        
        # Проверяем, что не остались множественные переносы строк (если не сохраняем параграфы)
        if '\n\n\n' in normalized_text:
            validation['warnings'].append("В нормализованном тексте остались множественные переносы строк")
        
        return validation 
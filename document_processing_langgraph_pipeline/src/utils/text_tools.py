"""
Утилиты для работы с текстом
"""

from typing import List, Dict, Any
from loguru import logger


class TextTools:
    """Утилиты для работы с текстом"""
    
    @staticmethod
    def split_into_sentences_simple(text: str, tokens: list) -> list:
        """Простое разбиение на предложения"""
        sentences = []
        current_sentence = []
        current_sentence_tokens = []
        
        for i, token in enumerate(tokens):
            current_sentence.append(i)
            current_sentence_tokens.append(token)
            
            # Проверяем, является ли токен концом предложения
            if token['text'] in ['.', '!', '?', '...', ";"]:
                # Восстанавливаем текст предложения из токенов
                sentence_text = ' '.join([t['text'] for t in current_sentence_tokens])
                
                sentences.append({
                    "text": sentence_text,
                    "start": 0,  # Упрощенно, так как у нас нет точных позиций
                    "end": len(sentence_text),
                    "tokens": current_sentence
                })
                current_sentence = []
                current_sentence_tokens = []
        
        # Добавляем последнее предложение
        if current_sentence:
            sentence_text = ' '.join([t['text'] for t in current_sentence_tokens])
            sentences.append({
                "text": sentence_text,
                "start": 0,  # Упрощенно, так как у нас нет точных позиций
                "end": len(sentence_text),
                "tokens": current_sentence
            })
        
        return sentences

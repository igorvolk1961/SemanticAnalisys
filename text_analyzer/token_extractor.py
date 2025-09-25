from typing import List, Dict, Set
from types import SimpleNamespace
from razdel import sentenize, tokenize
from slovnet import Syntax, Morph
from navec import Navec
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG
from src.utils.logger import setup_logger
from src.text_analyzer.model_manager import ModelManager
from src.backends.syntax_parser import SyntaxParser


class TokenExtractor:
    """Класс для извлечения токенов и предложений из текста"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация экстрактора токенов"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        self.model_manager = ModelManager()
        self.syntax_parser = SyntaxParser()
        
        # Кэш для лемм
        self.lemma_cache = {}
    
    def extract_tokens_and_sentences(self, text: str) -> Dict:
        """
        Извлекает токены и предложения из текста
        
        Args:
            text: Исходный текст
            
        Returns:
            Dict с токенами и предложениями
        """
        self.logger.info("=== Извлечение токенов и предложений ===")
        
        if not text or not text.strip():
            return {
                'tokens': {},
                'sentences': {},
                'token_count': 0,
                'sentence_count': 0
            }
        
        # Разбиваем на предложения
        sents = list(sentenize(text))
        sent_texts = [[token.text for token in tokenize(sent.text)] for sent in sents if sent.text]
        
        if not sent_texts:
            return {
                'tokens': {},
                'sentences': {},
                'token_count': 0,
                'sentence_count': 0
            }
        
        # Анализируем синтаксис и морфологию
        morph_markup_iter = self.model_manager.get_morph().map(sent_texts)
        
        tokens = {}
        sentences = {}
        token_id_counter = 1
        global_token_index = 0
        
        # Обрабатываем каждое предложение отдельно
        for sent_idx, sent_tokens in enumerate(sent_texts):
            sentence_id = f"s_{sent_idx + 1}"
            sentence_tokens_ids = []
            
            # Получаем синтаксическую разметку для предложения
            sent_text = ' '.join(sent_tokens)
            syntax_tokens = self.syntax_parser.parse(sent_text)
            
            # Получаем морфологическую разметку для предложения
            morph_markup = next(morph_markup_iter)
            
            # Объединяем синтаксические и морфологические данные
            for i, (st, mt) in enumerate(zip(syntax_tokens, morph_markup.tokens)):
                # Получаем лемму
                lemma = self._get_lemma(st['text'])
                
                # Создаем токен
                # Преобразуем head_id из формата 't_2' в число
                head_id = st['syntax']['head_id']
                if isinstance(head_id, str) and head_id.startswith('t_'):
                    numeric_head_id = int(head_id.split('_')[1])
                elif isinstance(head_id, str):
                    numeric_head_id = int(head_id)
                else:
                    numeric_head_id = head_id
                
                token_data = {
                    'id': f"t_{token_id_counter}",
                    'text': st['text'],
                    'sentence_id': sentence_id,
                    'position': token_id_counter,
                    'syntax': {
                        'head_id': numeric_head_id,
                        'relation': st['syntax']['relation'],
                        'head_text': st['syntax']['head_text']
                    },
                    'morph': {
                        'pos': mt.pos,
                        'lemma': lemma,
                        'features': dict(mt.feats)
                    }
                }
                
                tokens[f"t_{token_id_counter}"] = token_data
                sentence_tokens_ids.append(f"t_{token_id_counter}")
                token_id_counter += 1
            
            # Создаем предложение
            sentences[sentence_id] = {
                'id': sentence_id,
                'text': ' '.join([tokens[tid]['text'] for tid in sentence_tokens_ids]),
                'token_ids': sentence_tokens_ids,
                'token_count': len(sentence_tokens_ids)
            }
            
            global_token_index += len(sentence_tokens_ids)
        
        self.logger.info(f"Извлечено токенов: {len(tokens)}, предложений: {len(sentences)}")
        
        return {
            'tokens': tokens,
            'sentences': sentences,
            'token_count': len(tokens),
            'sentence_count': len(sentences)
        }
    
    def _get_lemma(self, token_text: str) -> str:
        """
        Получает лемму токена с кэшированием
        """
        if token_text in self.lemma_cache:
            return self.lemma_cache[token_text]
        
        # Используем простую лемматизацию через slovnet
        # Лемма будет получена позже через IntegratedMorphAnalyzer
        self.lemma_cache[token_text] = token_text.lower()
        return token_text.lower() 
import re
from typing import List, Dict, Set
from razdel import sentenize, tokenize
import pymorphy2
from slovnet import Morph
from navec import Navec
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG
from src.text_analyzer.model_manager import ModelManager

class MorphologicalAnalyzer:
    """Модуль для морфологического анализа текста"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация морфологического анализатора"""
        self.data_path = data_path
        self.pymorph = pymorphy2.MorphAnalyzer()
        
        # Загрузка моделей slovnet для морфологии
        self.model_manager = ModelManager()
        
        # Результаты анализа
        self.verbs_list = set()
        self.pronouns = []
        
    def step1_pymorphy_analysis(self, text: str) -> Dict:
        """
        Шаг 1: Анализ с помощью pymorphy2
        - Составление списка глаголов в исходной форме
        """
        self.verbs_list = set()
        morphological_data = []
        
        # Токенизация текста
        tokens = []
        for sent in sentenize(text):
            sent_tokens = [_.text for _ in tokenize(sent.text)]
            tokens.extend(sent_tokens)
        
        # Анализ каждого токена
        for token in tokens:
            # Пропускаем пунктуацию
            if not re.match(r'[а-яё]', token.lower()):
                continue
                
            parsed = self.pymorph.parse(token)
            if parsed:
                parse = parsed[0]  # берем первый разбор
                pos = parse.tag.POS
                
                # Составление списка глаголов
                if pos == 'VERB':
                    self.verbs_list.add(parse.normal_form)
                
                # Сохраняем морфологическую информацию
                morphological_data.append({
                    'token': token,
                    'lemma': parse.normal_form,
                    'pos': str(pos),
                    'tag': str(parse.tag)
                })
        
        return {
            'verbs_list': list(self.verbs_list),
            'morphological_data': morphological_data,
            'total_tokens': len(tokens)
        }
    
    def find_pronouns_with_slovnet(self, text: str) -> List[Dict]:
        """
        Выявление местоимений с помощью морфологического анализа slovnet
        """
        pronouns = []
        
        # Токенизация по предложениям
        for sent in sentenize(text):
            sent_tokens = list(tokenize(sent.text))
            tokens_text = [_.text for _ in sent_tokens]
            chunk = [tokens_text]
            
            # Морфологический анализ
            morph_markup = next(self.model_manager.get_morph().map(chunk))
            
            for i, token_markup in enumerate(morph_markup.tokens):
                # Ищем только личные местоимения, у которых есть признак 'Person'
                if token_markup.pos == 'PRON' and 'Person' in token_markup.feats:
                    original_token_substring = sent_tokens[i]
                    pronouns.append({
                        'token': token_markup.text,
                        'lemma': self.get_lemma_from_pymorphy(token_markup.text),
                        'start': sent.start + original_token_substring.start,
                        'stop': sent.start + original_token_substring.stop,
                        'morph_features': token_markup.feats
                    })
        
        self.pronouns = pronouns
        return pronouns
    
    def get_lemma_from_pymorphy(self, token_text: str) -> str:
        """
        Получение леммы из pymorphy2
        """
        parsed = self.pymorph.parse(token_text)
        if parsed:
            return parsed[0].normal_form
        return token_text
    
    def get_verbs_list(self) -> Set[str]:
        """Получить список глаголов"""
        return self.verbs_list
    
    def get_pronouns(self) -> List[Dict]:
        """Получить список местоимений"""
        return self.pronouns 
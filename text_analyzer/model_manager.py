from typing import Optional
from slovnet import NER, Morph
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG, SYNTAX_PARSER
from src.utils.logger import setup_logger


class ModelManager:
    """Централизованный менеджер моделей slovnet для избежания повторной инициализации"""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self.logger = setup_logger(__name__)
            self._models = {}
            self._initialized = True
            self.logger.info("ModelManager инициализирован")
    
    def get_navec(self) -> "Navec":
        """Получить модель Navec"""
        if 'navec' not in self._models:
            from navec import Navec
            self._models['navec'] = Navec.load(MODELS_CONFIG['navec_news'])
            self.logger.info("Модель Navec загружена")
        return self._models['navec']
    
    def get_syntax(self):
        if 'syntax' not in self._models:
            if SYNTAX_PARSER == 'spacy':
                from src.backends.spacy_syntax import SpacySyntax
                self._models['syntax'] = SpacySyntax()
            else:
                from navec import Navec
                from slovnet import Syntax
                navec = self.get_navec()
                syntax = Syntax.load(MODELS_CONFIG['slovnet_syntax'], batch_size=4)
                syntax.navec(navec)
                self._models['syntax'] = syntax
        return self._models['syntax']
    
    def get_morph(self) -> Morph:
        """Получить модель Morph"""
        if 'morph' not in self._models:
            self.logger.info("Загружаем модель Morph...")
            navec = self.get_navec()
            morph = Morph.load(MODELS_CONFIG['slovnet_morph'], batch_size=4)
            morph.navec(navec)
            self._models['morph'] = morph
            self.logger.info("Модель Morph загружена")
        return self._models['morph']
    
    def get_ner(self) -> NER:
        """Получить модель NER"""
        if 'ner' not in self._models:
            self.logger.info("Загружаем модель NER...")
            navec = self.get_navec()
            ner = NER.load(MODELS_CONFIG['slovnet_ner'], batch_size=4)
            ner.navec(navec)
            self._models['ner'] = ner
            self.logger.info("Модель NER загружена")
        return self._models['ner']
    
    def get_all_models(self) -> dict:
        """Получить все модели"""
        return {
            'navec': self.get_navec(),
            'syntax': self.get_syntax(),
            'morph': self.get_morph(),
            'ner': self.get_ner()
        }
    
    def clear_cache(self):
        """Очистить кэш моделей (для тестирования)"""
        self._models.clear()
        self.logger.info("Кэш моделей очищен")
    
    def get_morphological_analyzer(self, data_path: str = 'data/'):
        """Получить MorphologicalAnalyzer"""
        if 'morphological_analyzer' not in self._models:
            self.logger.info("Создаем MorphologicalAnalyzer...")
            # Ленивая загрузка для избежания циклического импорта
            from src.text_analyzer.morph import MorphologicalAnalyzer
            self._models['morphological_analyzer'] = MorphologicalAnalyzer(data_path)
            self.logger.info("MorphologicalAnalyzer создан")
        return self._models['morphological_analyzer']
    
    def get_loaded_models(self) -> list:
        """Получить список загруженных моделей"""
        return list(self._models.keys()) 
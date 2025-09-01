"""
Этап 1: Лингвистический анализ с использованием SpaCy
"""

import sys
from pathlib import Path
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    LinguisticAnalysisResult
)
from .fragment_base import BaseFragmentStage


class FragmentLinguisticAnalysisStage(BaseFragmentStage):
    """Этап лингвистического анализа фрагмента с использованием SpaCy"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.LINGUISTIC_ANALYSIS)
        self.nlp = None
        self._init_spacy()
    
    def _init_spacy(self):
        """Инициализация SpaCy модели"""
        try:
            import spacy
            # Пытаемся загрузить русскую модель
            try:
                self.nlp = spacy.load("ru_core_news_sm")
                logger.info("Загружена русская модель SpaCy: ru_core_news_sm")
            except OSError:
                # Если русская модель недоступна, используем английскую
                self.nlp = spacy.load("en_core_web_sm")
                logger.warning("Русская модель недоступна, используется английская: en_core_web_sm")
        except Exception as e:
            logger.error(f"Ошибка инициализации SpaCy: {e}")
            self.nlp = None
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Лингвистический анализ фрагмента"""
        self._log_stage_start(state)
        
        if not self.nlp:
            self._handle_error(state, Exception("SpaCy модель не инициализирована"))
            return state
        
        try:
            # Проверяем кэш
            cache_key = f"linguistic_analysis:{state.fragment_id}"
            cached_result = self._load_from_cache(state, cache_key)
            if cached_result:
                state.linguistic_analysis = LinguisticAnalysisResult(**cached_result)
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state
            
            # Выполняем лингвистический анализ
            doc = self.nlp(state.content)
            
            # Извлекаем токены (все данные в одном месте)
            tokens = []
            pos_distribution = {}
            unique_lemmas = set()
            
            for token in doc:
                # Подсчитываем распределение частей речи
                pos = token.pos_
                pos_distribution[pos] = pos_distribution.get(pos, 0) + 1
                
                # Собираем уникальные леммы
                if token.is_alpha and not token.is_stop:
                    unique_lemmas.add(token.lemma_)
                
                tokens.append({
                    "text": token.text,
                    "lemma": token.lemma_,
                    "pos": token.pos_,
                    "tag": token.tag_,
                    "dep": token.dep_,
                    "is_alpha": token.is_alpha,
                    "is_stop": token.is_stop,
                    "is_punct": token.is_punct,
                    "start": token.idx,
                    "end": token.idx + len(token.text),
                    "head": token.head.text if token.head else None,
                    "head_pos": token.head.pos_ if token.head else None
                })
            
            # Извлекаем предложения
            sentences = []
            for sent in doc.sents:
                sentences.append({
                    "text": sent.text,
                    "start": sent.start_char,
                    "end": sent.end_char,
                    "tokens": [token.i for token in sent]
                })
            
            # Создаем результат с агрегированной статистикой
            result = LinguisticAnalysisResult(
                tokens=tokens,
                sentences=sentences,
                token_count=len(tokens),
                sentence_count=len(sentences),
                pos_distribution=pos_distribution,
                lemma_count=len(unique_lemmas)
            )
            
            # Сохраняем результат
            state.linguistic_analysis = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result.dict())
            
            self._log_stage_end(state)
            logger.info(f"Лингвистический анализ завершен: {len(tokens)} токенов, {len(sentences)} предложений")
            
        except Exception as e:
            self._handle_error(state, e)
        
        return state

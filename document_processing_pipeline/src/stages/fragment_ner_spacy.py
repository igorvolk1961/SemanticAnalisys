"""
Этап 16: NER SpaCy
"""

import sys
from pathlib import Path
from loguru import logger
from typing import List, Dict, Optional, Any

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    EntityRecognitionResult
)
from .fragment_base import BaseFragmentStage
from utils.linguistic_analysis_utils import get_sentences


class FragmentNERSpacyStage(BaseFragmentStage):
    """Этап NER с использованием SpaCy"""

    def __init__(self):
        super().__init__(FragmentProcessingStage.NER_SPACY)
        self.nlp = None
        self._init_spacy()

    def _init_spacy(self):
        """Инициализация SpaCy модели"""
        try:
            import spacy
            # Загружаем русскую модель
            self.nlp = spacy.load("ru_core_news_sm")
            logger.info("Загружена русская модель SpaCy для NER: ru_core_news_sm")
        except OSError:
            logger.error("Русская модель SpaCy недоступна для NER")
            self.nlp = None
        except Exception as e:
            logger.error(f"Ошибка инициализации SpaCy для NER: {e}")
            self.nlp = None

    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """NER анализ фрагмента с использованием SpaCy"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "ner_spacy" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        # Проверяем и устанавливаем флаг force_restart
        self._check_and_set_force_restart(state)
        
        # Определяем ключ кэша
        cache_key = f"ner_spacy:{state.document_id}:{state.global_fragment_number}"
        
        # Проверяем кэш
        cached_result = self._load_from_cache(state, cache_key)
        if cached_result:
            state.ner_spacy = EntityRecognitionResult(**cached_result)
            state.current_stage = self.stage_name
            self._log_stage_end(state)
            return state

        # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
        if state.force_restart:
            self._load_previous_stages_from_cache(state)

        try:
            if not self.nlp:
                logger.warning("SpaCy модель не инициализирована, пропускаем NER")
                state.ner_spacy = EntityRecognitionResult(entities=[], method="spacy", confidence=0.0)
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state

            # Получаем предложения из лингвистического анализа
            sentences = get_sentences(state)
            
            # Конкатенируем предложения для получения обновленного текста
            sentences_text = []
            for sentence in sentences:
                sentence_text = sentence.get('text', '')
                if sentence_text:
                    sentences_text.append(sentence_text)
            
            text_to_analyze = ' '.join(sentences_text) if sentences_text else state.content
            logger.debug("Используем обновленный текст из предложений для NER анализа")

            # Выполняем NER анализ
            entities = self._extract_entities(text_to_analyze)
            
            # Создаем результат
            result = EntityRecognitionResult(
                entities=entities,
                method="spacy",
                confidence=1.0,  # SpaCy не предоставляет confidence, используем 1.0
                entity_categories={}  # TODO: добавить категоризацию сущностей
            )
            
            state.ner_spacy = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result)
            
            self._log_stage_end(state)
            return state
            
        except Exception as e:
            self._handle_error(state, e)
            return state

    def _extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Извлекает именованные сущности из текста"""
        if not self.nlp:
            return []
        
        try:
            doc = self.nlp(text)
            entities = []
            
            for ent in doc.ents:
                entity = {
                    "text": ent.text,
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                    "model": "spacy"
                }
                entities.append(entity)
                
                logger.debug(f"Извлечена сущность: {ent.text} ({ent.label_})")
            
            logger.info(f"Извлечено {len(entities)} именованных сущностей")
            return entities
            
        except Exception as e:
            logger.error(f"Ошибка извлечения сущностей: {e}")
            return []

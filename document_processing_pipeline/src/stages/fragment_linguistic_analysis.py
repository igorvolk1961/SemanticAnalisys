"""
Этап 1: Лингвистический анализ с использованием SpaCy и Slovnet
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
    """Этап лингвистического анализа фрагмента с использованием SpaCy и Slovnet"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.LINGUISTIC_ANALYSIS)
        self.nlp = None
        self.slovnet_backend = None
        self._init_spacy()
        self._init_slovnet()
    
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
    
    def _init_slovnet(self):
        """Инициализация Slovnet бэкенда"""
        try:
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            
            # Проверяем настройки лингвистического анализа
            pipeline_config = config.get('pipeline', {})
            linguistic_config = pipeline_config.get('linguistic_analysis', {})
            
            if not linguistic_config.get('use_slovnet', False):
                logger.info("Slovnet отключен в конфигурации")
                return
            
            # Загружаем конфигурацию slovnet
            slovnet_config_path = linguistic_config.get('slovnet_config', 'config/model/slovnet_http.yaml')
            
            import yaml
            from pathlib import Path
            
            config_path = Path(__file__).parent.parent.parent / slovnet_config_path
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    slovnet_config = yaml.safe_load(f)
                
                # Создаем бэкенд
                from core.backends import create_backend
                backend_config = slovnet_config.get('backend', {})
                self.slovnet_backend = create_backend(backend_config)
                logger.info("Slovnet бэкенд инициализирован")
            else:
                logger.warning(f"Файл конфигурации Slovnet не найден: {config_path}")
            
        except Exception as e:
            logger.warning(f"Ошибка инициализации Slovnet: {e}")
            self.slovnet_backend = None
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Лингвистический анализ фрагмента"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "linguistic_analysis" in state.stages_to_skip:
            logger.info(f"Пропускаем linguistic_analysis для фрагмента {state.fragment_id}")
            state.current_stage = self.stage_name
            return state
        
        if not self.nlp and not self.slovnet_backend:
            self._handle_error(state, Exception("Ни SpaCy, ни Slovnet не инициализированы"))
            return state
        
        try:
            # НЕ проверяем кэш - это создает слишком много записей
            # Вместо этого полагаемся на общий результат обработки фрагментов
            
            # Выполняем анализ с помощью SpaCy
            spacy_result = None
            if self.nlp:
                try:
                    spacy_result = self._analyze_with_spacy(state.content)
                    logger.info("SpaCy анализ завершен успешно")
                except Exception as e:
                    logger.warning(f"Ошибка SpaCy анализа: {e}")
            
            # Выполняем анализ с помощью Slovnet
            slovnet_result = None
            if self.slovnet_backend:
                try:
                    slovnet_result = await self._analyze_with_slovnet(state.content)
                    logger.info("Slovnet анализ завершен успешно")
                except Exception as e:
                    logger.warning(f"Ошибка Slovnet анализа: {e}")
            
            # Объединяем результаты
            combined_result = self._combine_results(spacy_result, slovnet_result)
            
            # Создаем результат
            result = LinguisticAnalysisResult(
                tokens=combined_result['tokens'],
                sentences=combined_result['sentences'],
                token_count=len(combined_result['tokens']),
                sentence_count=len(combined_result['sentences']),
                pos_distribution=combined_result['pos_distribution'],
                lemma_count=combined_result['lemma_count'],
                spacy_analysis=spacy_result,
                slovnet_analysis=slovnet_result
            )
            
            # Сохраняем результат
            state.linguistic_analysis = result
            state.current_stage = self.stage_name
            
            # НЕ сохраняем в кэш - это создает слишком много записей
            # Вместо этого сохраняем только общий результат обработки фрагментов
            
            self._log_stage_end(state)
            logger.info(f"Лингвистический анализ завершен: {len(combined_result['tokens'])} токенов, {len(combined_result['sentences'])} предложений")
            
        except Exception as e:
            self._handle_error(state, e)
        
        return state
    
    def _analyze_with_spacy(self, text: str) -> dict:
        """Анализ с помощью SpaCy"""
        doc = self.nlp(text)
        
        # Извлекаем токены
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
        
        return {
            "tokens": tokens,
            "sentences": sentences,
            "pos_distribution": pos_distribution,
            "lemma_count": len(unique_lemmas),
            "method": "spacy"
        }
    
    async def _analyze_with_slovnet(self, text: str) -> dict:
        """Анализ с помощью Slovnet"""
        try:
            # Отправляем запрос к Slovnet серверу
            response = await self.slovnet_backend.process_text(text)
            
            # Парсим результат
            tokens = []
            pos_distribution = {}
            unique_lemmas = set()
            
            # Slovnet возвращает данные в формате CoNLL-U
            lines = response.strip().split('\n')
            
            for line in lines:
                if line.startswith('#') or not line.strip():
                    continue
                
                parts = line.split('\t')
                if len(parts) >= 10:
                    token_id = parts[0]
                    token_text = parts[1]
                    lemma = parts[2]
                    pos = parts[3]
                    tag = parts[4]
                    dep = parts[7]
                    head = parts[6]
                    
                    # Подсчитываем распределение частей речи
                    pos_distribution[pos] = pos_distribution.get(pos, 0) + 1
                    
                    # Собираем уникальные леммы
                    if lemma and lemma != '_':
                        unique_lemmas.add(lemma)
                    
                    tokens.append({
                        "text": token_text,
                        "lemma": lemma if lemma != '_' else token_text,
                        "pos": pos,
                        "tag": tag,
                        "dep": dep,
                        "head": head if head != '0' else None,
                        "method": "slovnet"
                    })
            
            # Разбиваем на предложения (упрощенно)
            sentences = self._split_into_sentences_simple(text, tokens)
            
            return {
                "tokens": tokens,
                "sentences": sentences,
                "pos_distribution": pos_distribution,
                "lemma_count": len(unique_lemmas),
                "method": "slovnet"
            }
            
        except Exception as e:
            logger.error(f"Ошибка анализа Slovnet: {e}")
            return None
    
    def _split_into_sentences_simple(self, text: str, tokens: list) -> list:
        """Простое разбиение на предложения"""
        sentences = []
        current_sentence = []
        sentence_start = 0
        
        for i, token in enumerate(tokens):
            current_sentence.append(i)
            
            # Проверяем, является ли токен концом предложения
            if token['text'] in ['.', '!', '?', '...']:
                sentences.append({
                    "text": text[sentence_start:],
                    "start": sentence_start,
                    "end": len(text),
                    "tokens": current_sentence
                })
                current_sentence = []
                sentence_start = len(text)  # Упрощенно
        
        # Добавляем последнее предложение
        if current_sentence:
            sentences.append({
                "text": text[sentence_start:],
                "start": sentence_start,
                "end": len(text),
                "tokens": current_sentence
            })
        
        return sentences
    
    def _combine_results(self, spacy_result: dict, slovnet_result: dict) -> dict:
        """Объединяет результаты SpaCy и Slovnet, используя лучшие части каждой библиотеки"""
        if not spacy_result and not slovnet_result:
            return {
                "tokens": [],
                "sentences": [],
                "pos_distribution": {},
                "lemma_count": 0
            }
        
        # Проверяем настройку объединения
        from config import ConfigManager
        config_manager = ConfigManager()
        config = config_manager.get_config()
        pipeline_config = config.get('pipeline', {})
        linguistic_config = pipeline_config.get('linguistic_analysis', {})
        combine_results = linguistic_config.get('combine_results', True)
        
        # Если есть оба результата и включено объединение
        if spacy_result and slovnet_result and combine_results:
            logger.info("Объединяем результаты SpaCy и Slovnet")
            
            # Используем токены от Slovnet (лучше для русского языка)
            slovnet_tokens = slovnet_result['tokens']
            
            # Используем предложения от SpaCy (лучше синтаксический парсинг)
            spacy_sentences = spacy_result['sentences']
            
            # Объединяем распределение частей речи
            combined_pos_distribution = {}
            for pos, count in slovnet_result['pos_distribution'].items():
                combined_pos_distribution[pos] = count
            for pos, count in spacy_result['pos_distribution'].items():
                if pos in combined_pos_distribution:
                    combined_pos_distribution[pos] = max(combined_pos_distribution[pos], count)
                else:
                    combined_pos_distribution[pos] = count
            
            # Используем большее количество лемм
            combined_lemma_count = max(slovnet_result['lemma_count'], spacy_result['lemma_count'])
            
            # Обогащаем токены Slovnet синтаксической информацией от SpaCy
            enriched_tokens = self._enrich_tokens_with_spacy_info(slovnet_tokens, spacy_result['tokens'])
            
            return {
                "tokens": enriched_tokens,
                "sentences": spacy_sentences,
                "pos_distribution": combined_pos_distribution,
                "lemma_count": combined_lemma_count
            }
        
        # Если объединение отключено или есть только один результат, используем Slovnet как приоритет
        if slovnet_result:
            logger.info("Используем только результаты Slovnet")
            return {
                "tokens": slovnet_result['tokens'],
                "sentences": slovnet_result['sentences'],
                "pos_distribution": slovnet_result['pos_distribution'],
                "lemma_count": slovnet_result['lemma_count']
            }
        
        # Если есть только SpaCy
        if spacy_result:
            logger.info("Используем только результаты SpaCy")
            return {
                "tokens": spacy_result['tokens'],
                "sentences": spacy_result['sentences'],
                "pos_distribution": spacy_result['pos_distribution'],
                "lemma_count": spacy_result['lemma_count']
            }
        
        return {
            "tokens": [],
            "sentences": [],
            "pos_distribution": {},
            "lemma_count": 0
        }
    
    def _enrich_tokens_with_spacy_info(self, slovnet_tokens: list, spacy_tokens: list) -> list:
        """Обогащает токены Slovnet синтаксической информацией от SpaCy"""
        enriched_tokens = []
        
        # Создаем словарь SpaCy токенов для быстрого поиска
        spacy_token_dict = {}
        for token in spacy_tokens:
            spacy_token_dict[token['text']] = token
        
        for slovnet_token in slovnet_tokens:
            enriched_token = slovnet_token.copy()
            
            # Ищем соответствующий токен в SpaCy
            if slovnet_token['text'] in spacy_token_dict:
                spacy_token = spacy_token_dict[slovnet_token['text']]
                
                # Добавляем синтаксическую информацию от SpaCy
                enriched_token.update({
                    'spacy_dep': spacy_token.get('dep'),
                    'spacy_head': spacy_token.get('head'),
                    'spacy_head_pos': spacy_token.get('head_pos'),
                    'spacy_is_alpha': spacy_token.get('is_alpha'),
                    'spacy_is_stop': spacy_token.get('is_stop'),
                    'spacy_is_punct': spacy_token.get('is_punct'),
                    'spacy_start': spacy_token.get('start'),
                    'spacy_end': spacy_token.get('end')
                })
            
            enriched_tokens.append(enriched_token)
        
        return enriched_tokens

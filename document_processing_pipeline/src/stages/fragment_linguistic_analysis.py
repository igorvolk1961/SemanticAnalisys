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
            slovnet_config_path = linguistic_config.get('slovnet_config', 'config/model/slovnet.yaml')
            
            import yaml
            from pathlib import Path
            
            # Путь к конфигурации относительно папки пайплайна
            config_path = Path(__file__).parent.parent.parent / slovnet_config_path
            if config_path.exists():
                with open(config_path, 'r', encoding='utf-8') as f:
                    slovnet_config = yaml.safe_load(f)
                
                logger.info(f"Конфигурация Slovnet загружена из {config_path}")
                logger.info(f"Slovnet конфигурация: {slovnet_config}")
                
                # Создаем простую реализацию SlovnetBackend прямо здесь
                class SimpleSlovnetBackend:
                    def __init__(self, logging_config: dict, model_config: dict):
                        self.model_config = model_config
                        self.morph_model = None
                        self.syntax_model = None
                        self._init_models()
                    
                    def _init_models(self):
                        """Инициализация локальных моделей Slovnet"""
                        try:
                            from slovnet import Morph, Syntax
                            from navec import Navec
                            
                            # Загружаем модели из папки models
                            navec_path = self.model_config.get('navec_path')
                            morph_path = self.model_config.get('morph_path')
                            syntax_path = self.model_config.get('syntax_path')
                            
                            logger.info(f"Slovnet конфигурация: navec_path='{navec_path}', morph_path='{morph_path}', syntax_path='{syntax_path}'")
                            
                            try:
                                logger.info(f"Загружаем Navec модель из {navec_path}")
                                navec_model = Navec.load(navec_path)
                                logger.info("Navec модель загружена успешно")
                                
                                logger.info(f"Загружаем морфологическую модель из {morph_path}")
                                self.morph_model = Morph.load(morph_path)
                                self.morph_model.navec(navec_model)
                                logger.info("Морфологическая модель загружена успешно")
                                
                                logger.info(f"Загружаем синтаксическую модель из {syntax_path}")
                                self.syntax_model = Syntax.load(syntax_path)
                                self.syntax_model.navec(navec_model)
                                logger.info("Синтаксическая модель загружена успешно")
                                
                                logger.info("Все Slovnet модели загружены успешно")
                            except Exception as e:
                                logger.warning(f"Не удалось загрузить встроенные модели Slovnet: {e}")
                                logger.exception("Детали ошибки:")
                                self.syntax_model = None
                                self.morph_model = None
                        except ImportError as e:
                            logger.error(f"Slovnet не установлен: {e}")
                            self.syntax_model = None
                            self.morph_model = None

                    async def process_text(self, text: str) -> str:
                        """Обрабатывает текст через локальный Slovnet и возвращает результат анализа"""
                        if not self.syntax_model or not self.morph_model:
                            error_msg = f"Slovnet модели не инициализированы: syntax_model={self.syntax_model is not None}, morph_model={self.morph_model is not None}"
                            logger.error(error_msg)
                            raise RuntimeError(error_msg)
                        
                        logger.info(f"Начинаем анализ текста длиной {len(text)} символов")
                        
                        try:
                            # Анализируем текст
                            logger.debug("Разбиваем текст на предложения и токены")
                            chunk = []
                            from razdel import sentenize, tokenize
                            for sent in sentenize(text):
                                tokens = [_.text for _ in tokenize(sent.text)]
                                chunk.append(tokens)
                            
                            logger.debug(f"Создан chunk с {len(chunk)} предложениями")
                            
                            logger.debug("Выполняем синтаксический анализ")
                            syntax_markup = next(self.syntax_model.map(chunk))
                            logger.debug(f"Синтаксический анализ завершен: {type(syntax_markup)}")
                            
                            logger.debug("Выполняем морфологический анализ")
                            morph_markup = next(self.morph_model.map(chunk))
                            logger.debug(f"Морфологический анализ завершен: {type(morph_markup)}")
                            
                            # Проверяем, что объекты имеют атрибут tokens
                            if not hasattr(morph_markup, 'tokens'):
                                logger.error(f"morph_markup не имеет атрибута tokens: {type(morph_markup)}")
                                raise RuntimeError("morph_markup не имеет атрибута tokens")
                            
                            if not hasattr(syntax_markup, 'tokens'):
                                logger.error(f"syntax_markup не имеет атрибута tokens: {type(syntax_markup)}")
                                raise RuntimeError("syntax_markup не имеет атрибута tokens")
                            
                            logger.info(f"Slovnet анализ завершен: {len(morph_markup.tokens)} морфологических токенов, {len(syntax_markup.tokens)} синтаксических токенов")
                            
                            # Возвращаем объект с морфологическим и синтаксическим анализом
                            # Это позволит основному коду правильно обработать структуру Slovnet
                            class SlovnetResponse:
                                def __init__(self, morph_markup, syntax_markup):
                                    self.morph_markup = morph_markup
                                    self.syntax_markup = syntax_markup
                            
                            # Создаем и возвращаем объект ответа
                            response = SlovnetResponse(morph_markup, syntax_markup)
                            logger.debug(f"Создан объект SlovnetResponse: {response}")
                            return response
                            
                        except Exception as e:
                            logger.error(f"Ошибка анализа Slovnet: {e}")
                            # Возвращаем пустую строку вместо исключения, чтобы не прерывать выполнение
                            return ""

                SlovnetBackend = SimpleSlovnetBackend
                backend_config = slovnet_config.get('backend', {})
                logger.info(f"Slovnet backend конфигурация: {backend_config}")
                
                self.slovnet_backend = SlovnetBackend(
                    logging_config={},
                    model_config=backend_config
                )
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
            logger.info(f"Отправляем запрос к Slovnet для текста длиной {len(text)} символов")
            logger.debug(f"Текст для Slovnet: {text[:200]}...")
            
            # Отправляем запрос к Slovnet серверу
            response = await self.slovnet_backend.process_text(text)
            
            # Проверяем, что получили ответ
            if not response:
                logger.warning("Slovnet вернул пустой ответ")
                return {
                    "tokens": [],
                    "sentences": [],
                    "pos_distribution": {},
                    "lemma_count": 0,
                    "method": "slovnet",
                    "error": "Пустой ответ от Slovnet"
                }
            
            # Проверяем, что response является объектом SlovnetResponse
            if not hasattr(response, 'morph_markup') or not hasattr(response, 'syntax_markup'):
                logger.warning(f"Slovnet вернул неожиданный тип ответа: {type(response)}")
                return {
                    "tokens": [],
                    "sentences": [],
                    "pos_distribution": {},
                    "lemma_count": 0,
                    "method": "slovnet",
                    "error": f"Неожиданный тип ответа: {type(response)}"
                }
            
            logger.info(f"Получен ответ от Slovnet типа {type(response)}")
            logger.debug(f"Сырой ответ Slovnet: {response}")
            
            # Парсим результат
            tokens = []
            pos_distribution = {}
            unique_lemmas = set()
            
            # Slovnet возвращает объекты с морфологическим и синтаксическим анализом
            if hasattr(response, 'morph_markup') and hasattr(response, 'syntax_markup'):
                # Используем готовые объекты анализа
                morph_markup = response.morph_markup
                syntax_markup = response.syntax_markup
                
                # Проверяем, что объекты имеют атрибут tokens
                if not hasattr(morph_markup, 'tokens') or not hasattr(syntax_markup, 'tokens'):
                    logger.error(f"Объекты анализа не имеют атрибута tokens: morph_markup={type(morph_markup)}, syntax_markup={type(syntax_markup)}")
                    return {
                        "tokens": [],
                        "sentences": [],
                        "pos_distribution": {},
                        "lemma_count": 0,
                        "method": "slovnet",
                        "error": "Объекты анализа не имеют атрибута tokens"
                    }
                
                logger.info(f"Получены объекты анализа: morph_tokens={len(morph_markup.tokens)}, syntax_tokens={len(syntax_markup.tokens)}")
                logger.debug(f"Тип response: {type(response)}")
                logger.debug(f"Тип morph_markup: {type(morph_markup)}")
                logger.debug(f"Тип syntax_markup: {type(syntax_markup)}")
                
                # Создаем словарь синтаксических токенов для быстрого поиска
                syntax_dict = {}
                logger.debug(f"Обрабатываем {len(syntax_markup.tokens)} синтаксических токенов")
                
                for i, syntax_token in enumerate(syntax_markup.tokens):
                    logger.debug(f"Синтаксический токен {i}: {syntax_token} (тип: {type(syntax_token)})")
                    
                    # syntax_token имеет структуру: [('id', '1'), ('text', 'Слабыми'), ('head_id', '2'), ('rel', 'amod')]
                    if isinstance(syntax_token, (list, tuple)):
                        syntax_data = dict(syntax_token)
                        token_id = syntax_data.get('id', '0')
                        syntax_dict[token_id] = syntax_data
                        logger.debug(f"  Извлечено из кортежа: id={token_id}, text='{syntax_data.get('text', '')}', head_id='{syntax_data.get('head_id', '')}', rel='{syntax_data.get('rel', '')}'")
                    else:
                        # Если это объект с атрибутами
                        syntax_data = {
                            'id': getattr(syntax_token, 'id', '0'),
                            'text': getattr(syntax_token, 'text', ''),
                            'head_id': getattr(syntax_token, 'head_id', '0'),
                            'rel': getattr(syntax_token, 'rel', '')
                        }
                        syntax_dict[syntax_data['id']] = syntax_data
                        logger.debug(f"  Извлечено из объекта: id={syntax_data['id']}, text='{syntax_data['text']}', head_id='{syntax_data['head_id']}', rel='{syntax_data['rel']}'")
                
                logger.debug(f"Создан словарь синтаксических токенов: {syntax_dict}")
                
                # Обрабатываем морфологические токены
                logger.debug(f"Обрабатываем {len(morph_markup.tokens)} морфологических токенов")
                
                for i, morph_token in enumerate(morph_markup.tokens):
                    logger.debug(f"Морфологический токен {i}: {morph_token} (тип: {type(morph_token)})")
                    
                    # morph_token имеет структуру: [('text', 'Слабыми'), ('pos', 'ADJ'), ('feats', {'Case': 'Ins', 'Degree': 'Pos', 'Number': 'Plur'})]
                    if isinstance(morph_token, (list, tuple)):
                        morph_data = dict(morph_token)
                        token_text = morph_data.get('text', '')
                        pos = morph_data.get('pos', '')
                        feats = morph_data.get('feats', {})
                        logger.debug(f"  Извлечено из кортежа: text='{token_text}', pos='{pos}', feats={feats}")
                    else:
                        # Если это объект с атрибутами
                        token_text = getattr(morph_token, 'text', '')
                        pos = getattr(morph_token, 'pos', '')
                        feats = getattr(morph_token, 'feats', {})
                        logger.debug(f"  Извлечено из объекта: text='{token_text}', pos='{pos}', feats={feats}")
                    
                    # Ищем соответствующий синтаксический токен
                    syntax_data = syntax_dict.get(str(i + 1), {})
                    
                    # Подсчитываем распределение частей речи
                    pos_distribution[pos] = pos_distribution.get(pos, 0) + 1
                    
                    # Собираем уникальные леммы (используем текст как лемму, если нет отдельной леммы)
                    unique_lemmas.add(token_text)
                    
                    # Создаем токен с полной информацией
                    token = {
                        "text": token_text,
                        "lemma": token_text,  # Slovnet не предоставляет отдельные леммы
                        "pos": pos,
                        "feats": feats,  # Сохраняем все морфологические признаки
                        "dep": syntax_data.get('rel', ''),
                        "head": syntax_data.get('head_id', '0') if syntax_data.get('head_id', '0') != '0' else None,
                        "method": "slovnet",
                        "slovnet_id": str(i + 1)
                    }
                    
                    # Добавляем важные признаки отдельными полями для удобства
                    if feats:
                        token["case"] = feats.get('Case', '')
                        token["number"] = feats.get('Number', '')
                        token["gender"] = feats.get('Gender', '')
                        token["animacy"] = feats.get('Animacy', '')  # Одушевленность - важный параметр!
                        token["degree"] = feats.get('Degree', '')
                        token["tense"] = feats.get('Tense', '')
                        token["mood"] = feats.get('Mood', '')
                        token["person"] = feats.get('Person', '')
                        token["voice"] = feats.get('Voice', '')
                    
                    tokens.append(token)
                    
                    logger.debug(f"Токен {i+1}: '{token_text}' -> pos='{pos}', feats={feats}, dep='{token['dep']}', head='{token['head']}'")
                
                logger.info(f"Извлечено {len(tokens)} токенов из Slovnet")
                logger.info(f"Распределение частей речи Slovnet: {pos_distribution}")
                
                # Разбиваем на предложения (упрощенно)
                sentences = self._split_into_sentences_simple(text, tokens)
                logger.info(f"Разбито на {len(sentences)} предложений")
                
                result = {
                    "tokens": tokens,
                    "sentences": sentences,
                    "pos_distribution": pos_distribution,
                    "lemma_count": len(unique_lemmas),
                    "method": "slovnet"
                }
                
                logger.info(f"Slovnet анализ завершен: {len(tokens)} токенов, {len(sentences)} предложений, {len(unique_lemmas)} уникальных лемм")
                return result
            
            else:
                # Fallback: пытаемся парсить как CoNLL-U
                logger.warning("Slovnet вернул неожиданный формат, пытаемся парсить как CoNLL-U")
                return self._parse_conllu_fallback(response)
        
        except Exception as e:
            logger.error(f"Ошибка анализа Slovnet: {e}")
            return None
    
    def _parse_conllu_fallback(self, response: str) -> dict:
        """Fallback парсинг CoNLL-U формата"""
        try:
            tokens = []
            pos_distribution = {}
            unique_lemmas = set()
            
            lines = response.strip().split('\n')
            logger.info(f"Fallback: разобрано {len(lines)} строк из ответа Slovnet")
            
            for line_num, line in enumerate(lines):
                if line.startswith('#') or not line.strip():
                    logger.debug(f"Fallback: пропускаем строку {line_num}: {line}")
                    continue
                
                parts = line.split('\t')
                if len(parts) >= 10:
                    token_id = parts[0]
                    token_text = parts[1]
                    lemma = parts[2]
                    pos = parts[3]
                    tag = parts[4]
                    feats = parts[5]  # Морфологические признаки
                    dep = parts[7]
                    head = parts[6]
                    
                    logger.debug(f"Fallback токен {token_id}: '{token_text}' -> lemma='{lemma}', pos='{pos}', feats='{feats}', dep='{dep}', head='{head}'")
                    
                    # Подсчитываем распределение частей речи
                    pos_distribution[pos] = pos_distribution.get(pos, 0) + 1
                    
                    # Собираем уникальные леммы
                    if lemma and lemma != '_':
                        unique_lemmas.add(lemma)
                    
                    # Парсим морфологические признаки
                    parsed_feats = {}
                    if feats and feats != '_':
                        for feat in feats.split('|'):
                            if '=' in feat:
                                key, value = feat.split('=', 1)
                                parsed_feats[key] = value
                    
                    tokens.append({
                        "text": token_text,
                        "lemma": lemma if lemma != '_' else token_text,
                        "pos": pos,
                        "tag": tag,
                        "feats": parsed_feats,
                        "dep": dep,
                        "head": head if head != '0' else None,
                        "method": "slovnet_fallback"
                    })
                else:
                    logger.warning(f"Fallback: неожиданный формат строки {line_num}: {line} (частей: {len(parts)})")
            
            logger.info(f"Fallback: извлечено {len(tokens)} токенов из Slovnet")
            
            # Разбиваем на предложения (упрощенно)
            sentences = self._split_into_sentences_simple("", tokens)  # Пустой текст для fallback
            
            result = {
                "tokens": tokens,
                "sentences": sentences,
                "pos_distribution": pos_distribution,
                "lemma_count": len(unique_lemmas),
                "method": "slovnet_fallback"
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Ошибка fallback парсинга CoNLL-U: {e}")
            return {
                "tokens": [],
                "sentences": [],
                "pos_distribution": {},
                "lemma_count": 0,
                "method": "slovnet_fallback",
                "error": str(e)
            }
    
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
        # Проверяем, что результаты не None и являются словарями
        if not spacy_result or not isinstance(spacy_result, dict):
            spacy_result = None
        if not slovnet_result or not isinstance(slovnet_result, dict):
            slovnet_result = None
            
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
            slovnet_tokens = slovnet_result.get('tokens', [])
            
            # Используем предложения от SpaCy (лучше синтаксический парсинг)
            spacy_sentences = spacy_result.get('sentences', [])
            
            # Объединяем распределение частей речи
            combined_pos_distribution = {}
            slovnet_pos = slovnet_result.get('pos_distribution', {})
            spacy_pos = spacy_result.get('pos_distribution', {})
            
            for pos, count in slovnet_pos.items():
                combined_pos_distribution[pos] = count
            for pos, count in spacy_pos.items():
                if pos in combined_pos_distribution:
                    combined_pos_distribution[pos] = max(combined_pos_distribution[pos], count)
                else:
                    combined_pos_distribution[pos] = count
            
            # Используем большее количество лемм
            slovnet_lemma_count = slovnet_result.get('lemma_count', 0)
            spacy_lemma_count = spacy_result.get('lemma_count', 0)
            combined_lemma_count = max(slovnet_lemma_count, spacy_lemma_count)
            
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
                "tokens": slovnet_result.get('tokens', []),
                "sentences": slovnet_result.get('sentences', []),
                "pos_distribution": slovnet_result.get('pos_distribution', {}),
                "lemma_count": slovnet_result.get('lemma_count', 0)
            }
        
        # Если есть только SpaCy
        if spacy_result:
            logger.info("Используем только результаты SpaCy")
            return {
                "tokens": spacy_result.get('tokens', []),
                "sentences": spacy_result.get('sentences', []),
                "pos_distribution": spacy_result.get('pos_distribution', {}),
                "lemma_count": spacy_result.get('lemma_count', 0)
            }
        
        return {
            "tokens": [],
            "sentences": [],
            "pos_distribution": {},
            "lemma_count": 0
        }
    
    def _enrich_tokens_with_spacy_info(self, slovnet_tokens: list, spacy_tokens: list) -> list:
        """Обогащает токены Slovnet синтаксической информацией от SpaCy"""
        # Проверяем входные параметры
        if not slovnet_tokens or not isinstance(slovnet_tokens, list):
            return []
        if not spacy_tokens or not isinstance(spacy_tokens, list):
            return slovnet_tokens  # Возвращаем исходные токены, если SpaCy недоступен
            
        enriched_tokens = []
        
        # Создаем словарь SpaCy токенов для быстрого поиска
        spacy_token_dict = {}
        for token in spacy_tokens:
            if isinstance(token, dict) and 'text' in token:
                spacy_token_dict[token['text']] = token
        
        for slovnet_token in slovnet_tokens:
            # Проверяем, что токен является словарем с нужными полями
            if not isinstance(slovnet_token, dict) or 'text' not in slovnet_token:
                logger.warning(f"Пропускаем некорректный токен: {slovnet_token}")
                continue
                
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
                
                logger.debug(f"Обогащен токен '{slovnet_token['text']}' информацией от SpaCy")
            else:
                logger.debug(f"Токен '{slovnet_token['text']}' не найден в SpaCy")
            
            enriched_tokens.append(enriched_token)
        
        return enriched_tokens

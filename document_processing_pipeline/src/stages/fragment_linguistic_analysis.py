"""
Этап 1: Лингвистический анализ с использованием SpaCy и Slovnet
"""

import sys
import yaml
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
from backends.simple_slovnet_backend import SimpleSlovnetBackend
from utils.text_tools import TextTools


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
                
                # Используем импортированный SimpleSlovnetBackend

                backend_config = slovnet_config.get('backend', {})
                
                self.slovnet_backend = SimpleSlovnetBackend(
                    logging_config={},
                    model_config=backend_config
                )
                logger.info("Slovnet бэкенд инициализирован")
            else:
                logger.warning(f"Файл конфигурации Slovnet не найден: {config_path}")
            
        except Exception as e:
            logger.warning(f"Ошибка инициализации Slovnet: {e}")
            self.slovnet_backend = None
    
    async def process(self, state: FragmentProcessingState, save_to_cache: bool = True) -> FragmentProcessingState:
        """Лингвистический анализ фрагмента"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "linguistic_analysis" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        if not self.nlp and not self.slovnet_backend:
            self._handle_error(state, Exception("Ни SpaCy, ни Slovnet не инициализированы"))
            return state
        
        try:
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
                ner_entities=combined_result.get('ner_entities', []),
                token_count=len(combined_result['tokens']),
                sentence_count=len(combined_result['sentences']),
                pos_distribution=combined_result['pos_distribution'],
                lemma_count=combined_result['lemma_count'],
                spacy_analysis=spacy_result,
                slovnet_analysis=slovnet_result,
                compatibility_issues=combined_result.get('compatibility_issues', []),
                merge_operations=combined_result.get('merge_operations', [])
            )
            
            # Сохраняем результат
            state.linguistic_analysis = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш только если save_to_cache=True
            if save_to_cache:
                cache_key = f"linguistic_analysis:{state.document_id}:{state.global_fragment_number}"
                self._save_to_cache(state, cache_key, result.dict())
            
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
        
        for i, token in enumerate(doc):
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
                "head": token.head.i if token.head else None,  # Используем индекс токена-головы
                "head_pos": token.head.pos_ if token.head else None,
                "spacy_index": i  # Добавляем глобальный индекс в SpaCy документе
            })
        
        # Извлекаем NER-сущности
        ner_entities = []
        for ent in doc.ents:
            ner_entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
                "model": "spacy"
            })
        
        # Извлекаем предложения
        sentences = []
        for sent_idx, sent in enumerate(doc.sents):
            sentences.append({
                "text": sent.text,
                "start": sent.start_char,
                "end": sent.end_char,
                "tokens": [token.i for token in sent]
            })
            
            # Добавляем sentence_id к токенам этого предложения
            for token in sent:
                token_idx = token.i
                if token_idx < len(tokens):
                    tokens[token_idx]["sentence_id"] = sent_idx
        
        return {
            "tokens": tokens,
            "sentences": sentences,
            "ner_entities": ner_entities,
            "pos_distribution": pos_distribution,
            "lemma_count": len(unique_lemmas),
            "method": "spacy"
        }
    
    async def _analyze_with_slovnet(self, text: str) -> dict:
        """Анализ с помощью Slovnet"""
        try:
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
            
            # Парсим результат
            tokens = []
            pos_distribution = {}
            unique_lemmas = set()
            
            # Slovnet возвращает объекты с морфологическим и синтаксическим анализом
            if hasattr(response, 'morph_markup') and hasattr(response, 'syntax_markup'):
                # Используем готовые объекты анализа
                morph_markup = response.morph_markup
                syntax_markup = response.syntax_markup
                
                # Проверяем, что у нас есть токены для анализа
                if not morph_markup or not syntax_markup:
                    logger.error(f"Нет токенов для анализа: morph_markup={len(morph_markup) if morph_markup else 0}, syntax_markup={len(syntax_markup) if syntax_markup else 0}")
                    return {
                        "tokens": [],
                        "sentences": [],
                        "pos_distribution": {},
                        "lemma_count": 0,
                        "method": "slovnet",
                        "error": "Нет токенов для анализа"
                    }
                
                # Создаем словарь синтаксических токенов для быстрого поиска
                syntax_dict = {}
                
                for i, syntax_token in enumerate(syntax_markup):
                    # syntax_token имеет структуру: [('id', '1'), ('text', 'Слабыми'), ('head_id', '2'), ('rel', 'amod')]
                    if isinstance(syntax_token, (list, tuple)):
                        syntax_data = dict(syntax_token)
                        token_id = syntax_data.get('id', '0')
                        syntax_dict[token_id] = syntax_data
                    else:
                        # Если это объект с атрибутами
                        syntax_data = {
                            'id': getattr(syntax_token, 'id', '0'),
                            'text': getattr(syntax_token, 'text', ''),
                            'head_id': getattr(syntax_token, 'head_id', '0'),
                            'rel': getattr(syntax_token, 'rel', '')
                        }
                        syntax_dict[syntax_data['id']] = syntax_data
                
                # Обрабатываем морфологические токены
                for i, morph_token in enumerate(morph_markup):
                    # morph_token имеет структуру: [('text', 'Слабыми'), ('pos', 'ADJ'), ('feats', {'Case': 'Ins', 'Degree': 'Pos', 'Number': 'Plur'})]
                    if isinstance(morph_token, (list, tuple)):
                        morph_data = dict(morph_token)
                        token_text = morph_data.get('text', '')
                        pos = morph_data.get('pos', '')
                        feats = morph_data.get('feats', {})
                    else:
                        # Если это объект с атрибутами
                        token_text = getattr(morph_token, 'text', '')
                        pos = getattr(morph_token, 'pos', '')
                        feats = getattr(morph_token, 'feats', {})
                    
                    # Ищем соответствующий синтаксический токен
                    syntax_data = syntax_dict.get(str(i + 1), {})
                    
                    # Подсчитываем распределение частей речи
                    pos_distribution[pos] = pos_distribution.get(pos, 0) + 1
                    
                    # Создаем токен с полной информацией
                    token = {
                        "text": token_text,
                        "lemma": token_text,  # Будем заменять леммы из SpaCy при объединении
                        "pos": pos,
                        "feats": feats,  # Сохраняем все морфологические признаки
                        "method": "slovnet",
                        "global_id": str(i + 1)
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
                
                # Используем предложения от razdel из SlovnetResponse
                sentences = []
                if hasattr(response, 'sentences') and response.sentences:
                    for sent_idx, sent in enumerate(response.sentences):
                        sentences.append({
                            "text": sent["text"],
                            "start": sent["start"],
                            "end": sent["stop"],
                            "tokens": sent.get("tokens", [])  # Используем токены от razdel
                        })
                        
                        # Добавляем sentence_id к токенам этого предложения
                        sent_tokens = sent.get("tokens", [])
                        for token_idx in sent_tokens:
                            if token_idx < len(tokens):
                                tokens[token_idx]["sentence_id"] = sent_idx
                else:
                    # Fallback: используем простое разбиение
                    sentences = TextTools.split_into_sentences_simple(text, tokens)
                    # Для fallback разбиения добавляем sentence_id = 0 для всех токенов
                    for token in tokens:
                        token["sentence_id"] = 0
                
                result = {
                    "tokens": tokens,
                    "sentences": sentences,
                    "pos_distribution": pos_distribution,
                    "lemma_count": len(unique_lemmas),
                    "method": "slovnet"
                }
                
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
            
            for line_num, line in enumerate(lines):
                if line.startswith('#') or not line.strip():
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
                        "method": "slovnet_fallback"
                    })
            
            # Разбиваем на предложения (упрощенно)
            sentences = TextTools.split_into_sentences_simple("", tokens)  # Пустой текст для fallback
            
            # Добавляем sentence_id = 0 для всех токенов в fallback случае
            for token in tokens:
                token["sentence_id"] = 0
            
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
                "ner_entities": [],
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
            
            spacy_lemma_count = spacy_result.get('lemma_count', 0)
            
            # Обогащаем токены Slovnet синтаксической информацией от SpaCy
            slovnet_sentences = slovnet_result.get('sentences', [])
            spacy_sentences = spacy_result.get('sentences', [])
            enriched_tokens, compatibility_info = self._enrich_tokens_with_spacy_info(
                slovnet_tokens, spacy_result['tokens'], 
                slovnet_sentences, spacy_sentences
            )
            
            result = {
                "tokens": enriched_tokens,
                "sentences": compatibility_info.get("updated_spacy_sentences", spacy_sentences),
                "ner_entities": spacy_result.get('ner_entities', []),
                "pos_distribution": combined_pos_distribution,
                "lemma_count": spacy_lemma_count
            }
            
            # Добавляем информацию о совместимости в результат
            result["compatibility_issues"] = compatibility_info.get("compatibility_issues", [])
            result["merge_operations"] = compatibility_info.get("merge_operations", [])
            
            if not compatibility_info["is_compatible"]:
                logger.info(f"Добавлено {len(compatibility_info['compatibility_issues'])} предупреждений о совместимости в результат")
            
            return result
        
        # Если объединение отключено или есть только один результат, используем Slovnet как приоритет
        if slovnet_result:
            logger.info("Используем только результаты Slovnet")
            return {
                "tokens": slovnet_result.get('tokens', []),
                "sentences": slovnet_result.get('sentences', []),
                "ner_entities": spacy_result.get('ner_entities', []) if spacy_result else [],
                "pos_distribution": slovnet_result.get('pos_distribution', {}),
                "lemma_count": slovnet_result.get('lemma_count', 0)
            }
        
        # Если есть только SpaCy
        if spacy_result:
            logger.info("Используем только результаты SpaCy")
            return {
                "tokens": spacy_result.get('tokens', []),
                "sentences": spacy_result.get('sentences', []),
                "ner_entities": spacy_result.get('ner_entities', []),
                "pos_distribution": spacy_result.get('pos_distribution', {}),
                "lemma_count": spacy_result.get('lemma_count', 0)
            }
        
        return {
            "tokens": [],
            "sentences": [],
            "ner_entities": [],
            "pos_distribution": {},
            "lemma_count": 0
        }
    
    def _enrich_tokens_with_spacy_info(self, slovnet_tokens: list, spacy_tokens: list, 
                                     slovnet_sentences: list = None, spacy_sentences: list = None) -> tuple:
        """Обогащает токены Slovnet синтаксической информацией от SpaCy"""
        # Проверяем входные параметры
        if not slovnet_tokens or not isinstance(slovnet_tokens, list):
            return [], {"compatibility_issues": ["Нет токенов Slovnet для обогащения"]}
        if not spacy_tokens or not isinstance(spacy_tokens, list):
            return slovnet_tokens, {"compatibility_issues": ["Нет токенов SpaCy для обогащения"]}
        
        
        # Проверяем соответствие предложений и токенов, получаем обновленные токены
        compatibility_result = self._validate_sentences_and_tokens_compatibility(
            slovnet_sentences, spacy_sentences, slovnet_tokens, spacy_tokens
        )
        
        # Используем обновленные токены SpaCy, если они были выровнены
        if 'updated_spacy_tokens' in compatibility_result:
            spacy_tokens = compatibility_result['updated_spacy_tokens']
            spacy_sentences = compatibility_result['updated_spacy_sentences']
        
        # Выполняем обогащение даже при несоответствии, но с предупреждением
        if not compatibility_result["is_compatible"]:
            logger.warning("Обнаружены несоответствия между Slovnet и SpaCy, но продолжаем обогащение")
            
        enriched_tokens = []
        
        # Сопоставляем токены по индексам (длины списков одинаковые)
        for i, slovnet_token in enumerate(slovnet_tokens):
            # Проверяем, что токен является словарем с нужными полями
            if not isinstance(slovnet_token, dict) or 'text' not in slovnet_token:
                logger.warning(f"Пропускаем некорректный токен Slovnet: {slovnet_token}")
                continue
                
            enriched_token = slovnet_token.copy()
            
            # Получаем соответствующий токен SpaCy по индексу
            if i < len(spacy_tokens):
                spacy_token = spacy_tokens[i]
                
                # Проверяем, что токены SpaCy тоже корректные
                if not isinstance(spacy_token, dict) or 'text' not in spacy_token:
                    logger.warning(f"Пропускаем некорректный токен SpaCy: {spacy_token}")
                    enriched_tokens.append(enriched_token)
                    continue
                
                # Проверяем, что тексты токенов совпадают
                if slovnet_token['text'] != spacy_token['text']:
                    error_msg = f"Тексты токенов не совпадают на позиции {i}: Slovnet='{slovnet_token['text']}', SpaCy='{spacy_token['text']}'"
                    logger.error(error_msg)
                    raise ValueError(error_msg)
                
                # Заменяем лемму из Slovnet на лемму из SpaCy
                enriched_token['lemma'] = spacy_token.get('lemma', slovnet_token['text'])
                
                # Добавляем синтаксическую информацию от SpaCy
                enriched_token.update({
                    'spacy_dep': spacy_token.get('dep'),
                    'spacy_head': spacy_token.get('head'),
                    'spacy_head_pos': spacy_token.get('head_pos'),
                    'spacy_is_alpha': spacy_token.get('is_alpha'),
                    'spacy_is_stop': spacy_token.get('is_stop'),
                    'spacy_is_punct': spacy_token.get('is_punct'),
                    'spacy_start': spacy_token.get('start'),
                    'spacy_end': spacy_token.get('end'),
                    'spacy_index': spacy_token.get('spacy_index')
                })
            else:
                logger.warning(f"Нет соответствующего токена SpaCy для позиции {i}")
            
            enriched_tokens.append(enriched_token)
        
        # Возвращаем обогащенные токены и информацию о совместимости
        return enriched_tokens, compatibility_result
    
    def _validate_sentences_and_tokens_compatibility(self, slovnet_sentences: list, spacy_sentences: list,
                                                   slovnet_tokens: list, spacy_tokens: list) -> tuple:
        """Проверяет совместимость предложений и токенов между Slovnet и SpaCy"""
        compatibility_issues = []
        
        try:
            # Проверяем, что у нас есть данные для сравнения
            if not slovnet_sentences or not spacy_sentences:
                logger.info("Нет данных о предложениях для сравнения")
                return {"is_compatible": True, "compatibility_issues": []}
            
            # Проверяем количество предложений
            if len(slovnet_sentences) != len(spacy_sentences):
                issue = f"Количество предложений не совпадает: Slovnet={len(slovnet_sentences)}, SpaCy={len(spacy_sentences)}"
                logger.warning(issue)
                compatibility_issues.append(issue)
            
            # Проверяем соответствие текста предложений
            for i, (slovnet_sent, spacy_sent) in enumerate(zip(slovnet_sentences, spacy_sentences)):
                slovnet_text = slovnet_sent.get('text', '').strip()
                spacy_text = spacy_sent.get('text', '').strip()
                
                if slovnet_text != spacy_text:
                    issue = f"Текст предложения {i} не совпадает: Slovnet='{slovnet_text}', SpaCy='{spacy_text}'"
                    logger.warning(issue)
                    compatibility_issues.append(issue)
                
                # Проверяем токены в предложении
                slovnet_sent_tokens = slovnet_sent.get('tokens', [])
                spacy_sent_tokens = spacy_sent.get('tokens', [])
                
                if len(slovnet_sent_tokens) != len(spacy_sent_tokens):
                    # Получаем текстовые значения токенов для диагностики
                    slovnet_texts = []
                    spacy_texts = []
                    
                    # Извлекаем тексты токенов Slovnet по их индексам
                    for token_id in slovnet_sent_tokens:
                        if isinstance(token_id, int) and 0 <= token_id < len(slovnet_tokens):
                            token_text = slovnet_tokens[token_id].get('text', str(token_id))
                            slovnet_texts.append(token_text)
                        else:
                            # Если token_id выходит за границы, выбрасываем исключение
                            error_msg = f"Token ID {token_id} выходит за границы slovnet_tokens (длина: {len(slovnet_tokens)})"
                            logger.error(error_msg)
                            raise IndexError(error_msg)
                    
                    # Извлекаем тексты токенов SpaCy по их индексам
                    for token_id in spacy_sent_tokens:
                        if isinstance(token_id, int) and 0 <= token_id < len(spacy_tokens):
                            token_text = spacy_tokens[token_id].get('text', str(token_id))
                            spacy_texts.append(token_text)
                        else:
                            # Если token_id выходит за границы, выбрасываем исключение
                            error_msg = f"Token ID {token_id} выходит за границы spacy_tokens (длина: {len(spacy_tokens)})"
                            logger.error(error_msg)
                            raise IndexError(error_msg)
                    
                    # Анализируем возможные причины несовпадения
                    analysis_result = self._analyze_token_mismatch(slovnet_texts, spacy_texts)
                    analysis = analysis_result['analysis']
                    merge_instructions = analysis_result['merge_instructions']
                    
                    # Если есть инструкции для объединения токенов, применяем их
                    if merge_instructions:
                        logger.info(f"Найдены инструкции для объединения токенов в предложении {i}: {len(merge_instructions)} операций")
                        
                        # Группируем инструкции по библиотекам
                        spacy_instructions = [inst for inst in merge_instructions if inst['target_library'] == 'spacy']
                        slovnet_instructions = [inst for inst in merge_instructions if inst['target_library'] == 'slovnet']
                        
                        # Применяем инструкции для SpaCy
                        if spacy_instructions:
                            logger.info(f"Применяем {len(spacy_instructions)} инструкций для SpaCy")
                            try:
                                # Применяем инструкции к исходным данным SpaCy
                                spacy_tokens, spacy_sentences = self._apply_merge_instructions(
                                    spacy_tokens, spacy_sentences, spacy_instructions, i
                                )
                                
                                # Используем обновленное предложение напрямую
                                updated_spacy_sent = spacy_sentences[i]
                                new_spacy_sent_tokens = updated_spacy_sent.get('tokens', [])
                                
                                if len(new_spacy_sent_tokens) == len(slovnet_sent_tokens):
                                    logger.info(f"Успешно объединили токены SpaCy в предложении {i}: {len(spacy_sent_tokens)} -> {len(new_spacy_sent_tokens)}")
                                    # Обновляем исходные данные
                                    spacy_sent['tokens'] = new_spacy_sent_tokens
                                    issue = f"Количество токенов в предложении {i} исправлено путем объединения SpaCy: {len(spacy_sent_tokens)} -> {len(new_spacy_sent_tokens)}"
                                else:
                                    issue = f"Количество токенов в предложении {i} не совпадает: Slovnet={len(slovnet_sent_tokens)}, SpaCy={len(new_spacy_sent_tokens)}. {analysis}. Попытка объединения SpaCy не дала результата."
                            except Exception as e:
                                logger.warning(f"Ошибка при применении инструкций SpaCy в предложении {i}: {e}")
                                issue = f"Количество токенов в предложении {i} не совпадает: Slovnet={len(slovnet_sent_tokens)}, SpaCy={len(spacy_sent_tokens)}. {analysis}. Ошибка объединения SpaCy."
                        
                        # Применяем инструкции для Slovnet
                        elif slovnet_instructions:
                            logger.info(f"Применяем {len(slovnet_instructions)} инструкций для Slovnet")
                            try:
                                # Применяем инструкции к исходным данным Slovnet
                                slovnet_tokens, slovnet_sentences = self._apply_merge_instructions(
                                    slovnet_tokens, slovnet_sentences, slovnet_instructions, i
                                )
                                
                                # Используем обновленное предложение напрямую
                                updated_slovnet_sent = slovnet_sentences[i]
                                new_slovnet_sent_tokens = updated_slovnet_sent.get('tokens', [])
                                
                                if len(new_slovnet_sent_tokens) == len(spacy_sent_tokens):
                                    logger.info(f"Успешно объединили токены Slovnet в предложении {i}: {len(slovnet_sent_tokens)} -> {len(new_slovnet_sent_tokens)}")
                                    # Обновляем исходные данные
                                    slovnet_sent['tokens'] = new_slovnet_sent_tokens
                                    issue = f"Количество токенов в предложении {i} исправлено путем объединения Slovnet: {len(slovnet_sent_tokens)} -> {len(new_slovnet_sent_tokens)}"
                                else:
                                    issue = f"Количество токенов в предложении {i} не совпадает: Slovnet={len(new_slovnet_sent_tokens)}, SpaCy={len(spacy_sent_tokens)}. {analysis}. Попытка объединения Slovnet не дала результата."
                            except Exception as e:
                                logger.warning(f"Ошибка при применении инструкций Slovnet в предложении {i}: {e}")
                                issue = f"Количество токенов в предложении {i} не совпадает: Slovnet={len(slovnet_sent_tokens)}, SpaCy={len(spacy_sent_tokens)}. {analysis}. Ошибка объединения Slovnet."
                        else:
                            issue = f"Количество токенов в предложении {i} не совпадает: Slovnet={len(slovnet_sent_tokens)}, SpaCy={len(spacy_sent_tokens)}. {analysis}. Найдены инструкции для объединения: SpaCy={len(spacy_instructions)}, Slovnet={len(slovnet_instructions)}."
                    else:
                        issue = f"Количество токенов в предложении {i} не совпадает: Slovnet={len(slovnet_sent_tokens)}, SpaCy={len(spacy_sent_tokens)}. {analysis}"
                    logger.warning(issue)
                    compatibility_issues.append(issue)
            
            
            is_compatible = len(compatibility_issues) == 0
            
            if is_compatible:
                logger.info("Предложения и токены Slovnet и SpaCy совместимы")
            else:
                logger.warning(f"Обнаружено {len(compatibility_issues)} несоответствий между Slovnet и SpaCy")
            
            return {
                "is_compatible": is_compatible,
                "compatibility_issues": compatibility_issues,
                "merge_operations": [],  # Пока пустой, можно добавить детали операций объединения
                "updated_spacy_tokens": spacy_tokens,
                "updated_spacy_sentences": spacy_sentences
            }
            
        except Exception as e:
            error_msg = f"Ошибка при проверке совместимости: {e}"
            logger.error(error_msg)
            return {
                "is_compatible": False,
                "compatibility_issues": [error_msg],
                "updated_spacy_tokens": spacy_tokens,
                "updated_spacy_sentences": spacy_sentences
            }
    
    def _analyze_token_mismatch(self, slovnet_texts: list, spacy_texts: list) -> dict:
        """Анализирует причины несовпадения токенов между Slovnet и SpaCy, ища цепочки совпадающих токенов"""
        try:
            # Объединяем все токены в строки для сравнения
            slovnet_combined = ''.join(slovnet_texts)
            spacy_combined = ''.join(spacy_texts)
            
            # Если объединенные строки не совпадают, это серьезная ошибка
            if slovnet_combined != spacy_combined:
                error_msg = f"Тексты не совпадают: Slovnet='{slovnet_combined}', SpaCy='{spacy_combined}'"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            # Ищем цепочки совпадающих токенов
            matched_chains, unmatched_slovnet, unmatched_spacy = self._find_token_chains(slovnet_texts, spacy_texts)
            
            # Определяем стратегию объединения токенов
            merge_instructions = []
            analysis_parts = []
            
            # Определяем, какая библиотека разделила токены
            if len(slovnet_texts) < len(spacy_texts) and unmatched_spacy:
                # SpaCy разделил токены, нужно объединить токены SpaCy
                target_library = 'spacy'
                source_library = 'slovnet'
                source_texts = slovnet_texts
                target_texts = spacy_texts
                unmatched_source = unmatched_slovnet
                unmatched_target = unmatched_spacy
            elif len(spacy_texts) < len(slovnet_texts) and unmatched_slovnet:
                # Slovnet разделил токены, нужно объединить токены Slovnet
                target_library = 'slovnet'
                source_library = 'spacy'
                source_texts = spacy_texts
                target_texts = slovnet_texts
                unmatched_source = unmatched_spacy
                unmatched_target = unmatched_slovnet
            else:
                # Неопределенная ситуация
                target_library = None
                source_library = None
                source_texts = []
                target_texts = []
                unmatched_source = []
                unmatched_target = []
            
            if target_library and unmatched_target:
                # Создаем инструкции для объединения токенов
                target_idx = 0
                source_idx = 0
                
                for source_token in source_texts:
                    if source_token in matched_chains:
                        # Токен совпадает, пропускаем
                        target_idx += 1
                        source_idx += 1
                        continue
                    
                    # Ищем соответствующие токены target для объединения
                    if source_idx < len(unmatched_source) and target_idx < len(unmatched_target):
                        target_source = unmatched_source[source_idx]
                        target_tokens_to_merge = []
                        combined_text = ""
                        
                        # Собираем токены target, пока не получим текст, похожий на source токен
                        while (target_idx < len(unmatched_target) and 
                               len(combined_text + unmatched_target[target_idx]) <= len(target_source) + 2):
                            target_tokens_to_merge.append(target_idx)
                            combined_text += unmatched_target[target_idx]
                            target_idx += 1
                        
                        if len(target_tokens_to_merge) > 1:
                            # Найдем индексы в исходном списке
                            start_idx = self._find_token_start_index(target_texts, unmatched_target[target_tokens_to_merge[0]])
                            if start_idx is not None:
                                merge_instructions.append({
                                    'action': 'merge',
                                    'target_library': target_library,
                                    'source_library': source_library,
                                    'start_index': start_idx,
                                    'count': len(target_tokens_to_merge),
                                    'target_text': target_source,
                                    'source_tokens': [unmatched_target[i] for i in target_tokens_to_merge]
                                })
                        
                        source_idx += 1
            
            # Добавляем несовпадающие токены в анализ
            if unmatched_slovnet:
                analysis_parts.append(f"Несовпадающие Slovnet токены: '{unmatched_slovnet}'")
            
            if unmatched_spacy:
                analysis_parts.append(f"Несовпадающие SpaCy токены: '{unmatched_spacy}'")
            
            analysis_text = "Анализ: " + "; ".join(analysis_parts) if analysis_parts else "Причины несовпадения не выявлены"
            
            return {
                'analysis': analysis_text,
                'merge_instructions': merge_instructions,
                'unmatched_slovnet': unmatched_slovnet,
                'unmatched_spacy': unmatched_spacy
            }
                
        except Exception as e:
            return {
                'analysis': f"Ошибка анализа: {e}",
                'merge_instructions': [],
                'unmatched_slovnet': [],
                'unmatched_spacy': []
            }
    
    def _find_token_chains(self, slovnet_texts: list, spacy_texts: list) -> tuple:
        """Находит цепочки совпадающих токенов между Slovnet и SpaCy"""
        matched_chains = []
        unmatched_slovnet = slovnet_texts.copy()
        unmatched_spacy = spacy_texts.copy()
        
        # Проходим по всем возможным комбинациям токенов
        i = 0
        while i < len(unmatched_slovnet):
            # Ищем максимальную цепочку, начинающуюся с токена i
            best_chain = None
            best_chain_length = 0
            best_spacy_start = -1
            
            for j in range(len(unmatched_spacy)):
                # Проверяем, сколько токенов совпадают, начиная с позиций i и j
                chain_length = 0
                k = 0
                while (i + k < len(unmatched_slovnet) and 
                       j + k < len(unmatched_spacy) and 
                       unmatched_slovnet[i + k] == unmatched_spacy[j + k]):
                    chain_length += 1
                    k += 1
                
                # Если нашли цепочку длиннее текущей лучшей
                if chain_length > best_chain_length:
                    best_chain_length = chain_length
                    best_spacy_start = j
                    best_chain = {
                        'slovnet_tokens': unmatched_slovnet[i:i + chain_length],
                        'spacy_tokens': unmatched_spacy[j:j + chain_length],
                        'length': chain_length
                    }
            
            # Если нашли совпадающую цепочку
            if best_chain and best_chain_length > 0:
                matched_chains.append(best_chain)
                
                # Удаляем совпадающие токены из списков несовпадающих
                for k in range(best_chain_length):
                    if i < len(unmatched_slovnet):
                        unmatched_slovnet.pop(i)
                    if best_spacy_start < len(unmatched_spacy):
                        unmatched_spacy.pop(best_spacy_start)
                
                # Не увеличиваем i, так как мы удалили элемент
            else:
                # Если не нашли совпадение, переходим к следующему токену
                i += 1
        
        return matched_chains, unmatched_slovnet, unmatched_spacy
    
    def _find_token_start_index(self, token_list: list, target_token: str) -> int:
        """Находит начальный индекс токена в списке"""
        for i, token in enumerate(token_list):
            if token == target_token:
                return i
        return None
    
    def _apply_merge_instructions(self, tokens: list, sentences: list, merge_instructions: list, sentence_index: int = 0) -> tuple:
        """Применяет инструкции по объединению токенов и исправляет ссылки head"""
        try:
            if not merge_instructions:
                return tokens, sentences, {}
            
            # Создаем маппинг старых индексов на новые
            old_to_new_mapping = {}
            new_tokens = tokens.copy()
            original_length = len(tokens)  # Сохраняем исходную длину
            
            # Применяем инструкции в обратном порядке (от большего к меньшему)
            sorted_instructions = sorted(merge_instructions, key=lambda x: x['start_index'], reverse=True)
            
            for instruction in sorted_instructions:
                start_idx = instruction['start_index']
                count = instruction['count']
                target_text = instruction['target_text']
                
                # start_idx - это индекс от начала предложения, нужно найти глобальный индекс
                # Используем переданный sentence_index для определения нужного предложения
                if sentence_index >= len(sentences):
                    logger.warning(f"Индекс предложения {sentence_index} выходит за границы списка предложений")
                    continue
                
                sent = sentences[sentence_index]
                sent_tokens = sent.get('tokens', [])
                
                if start_idx >= len(sent_tokens):
                    logger.warning(f"start_idx={start_idx} выходит за границы токенов предложения {sentence_index}")
                    continue
                
                # Найдем глобальный индекс первого токена предложения
                if sent_tokens:
                    global_start_idx = sent_tokens[0] + start_idx
                else:
                    logger.warning(f"Предложение {sentence_index} не содержит токенов")
                    continue
                
                if global_start_idx + count > original_length:
                    logger.warning(f"Инструкция выходит за границы списка токенов: global_start={global_start_idx}, count={count}, len={original_length}")
                    continue
                
                # Объединяем токены
                tokens_to_merge = new_tokens[global_start_idx:global_start_idx + count]
                
                # Создаем объединенный токен
                merged_token = tokens_to_merge[0].copy() if isinstance(tokens_to_merge[0], dict) else {'text': str(tokens_to_merge[0])}
                merged_token['text'] = target_text
                
                # Собираем номера объединенных токенов
                merged_from = []
                for token in tokens_to_merge:
                    if isinstance(token, dict) and 'token_id' in token:
                        merged_from.append(token['token_id'])
                    else:
                        # Если токен не словарь, используем его индекс в списке
                        merged_from.append(global_start_idx + tokens_to_merge.index(token))
                
                merged_token['merged_from'] = merged_from
                
                # Заменяем группу токенов на объединенный
                new_tokens = new_tokens[:global_start_idx] + [merged_token] + new_tokens[global_start_idx + count:]
                
                # Обновляем маппинг для всех объединенных токенов
                new_index = global_start_idx
                for i in range(count):
                    old_to_new_mapping[global_start_idx + i] = new_index
                
                # Обновляем маппинг для всех токенов после объединения
                for old_idx in range(global_start_idx + count, original_length):
                    # old_idx гарантированно НЕ входит в old_to_new_mapping
                    old_to_new_mapping[old_idx] = old_idx - (count - 1)
            
            # Обновляем ссылки head в токенах
            for token in new_tokens:
                if isinstance(token, dict) and 'head' in token:
                    old_head = token['head']
                    if old_head in old_to_new_mapping:
                        token['head'] = old_to_new_mapping[old_head]
                    # Если head не найден в маппинге, оставляем без изменений
            
            # Обновляем предложения с новыми индексами токенов
            updated_sentences = []
            for sent in sentences:
                updated_sent = sent.copy()
                updated_tokens = []
                
                for token_id in sent.get('tokens', []):
                    if token_id in old_to_new_mapping:
                        new_token_id = old_to_new_mapping[token_id]
                        if new_token_id < len(new_tokens):
                            # Проверяем, является ли этот токен первым в группе объединения
                            merged_token = new_tokens[new_token_id]
                            if isinstance(merged_token, dict) and 'merged_from' in merged_token:
                                # Если это объединенный токен, добавляем только если token_id первый в merged_from
                                if token_id == merged_token['merged_from'][0]:
                                    updated_tokens.append(new_token_id)
                            else:
                                # Если это обычный токен, добавляем
                                updated_tokens.append(new_token_id)
                        else:
                            error_msg = f"Новый индекс токена {new_token_id} выходит за границы списка (длина: {len(new_tokens)})"
                            logger.error(error_msg)
                            raise IndexError(error_msg)
                    else:
                        # Если токен не найден в маппинге, оставляем без изменений
                        updated_tokens.append(token_id)
                
                updated_sent['tokens'] = updated_tokens
                updated_sentences.append(updated_sent)
            
            logger.info(f"Применено {len(merge_instructions)} инструкций по объединению токенов")
            return new_tokens, updated_sentences
            
        except Exception as e:
            logger.error(f"Ошибка при применении инструкций объединения: {e}")
            return tokens, sentences, {}
    

from typing import List, Dict, Set, Optional
from types import SimpleNamespace
from razdel import sentenize, tokenize
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG, MODALITY_CONFIG, ACTION_DETECTION_CONFIG, NER_TO_READABLE_MAPPING
from src.utils.logger import setup_logger
from src.text_analyzer.phrase_analyzer import PhraseAnalyzer
from src.text_analyzer.model_manager import ModelManager
import re
from src.backends.ollama_client import OllamaClient
from src.text_analyzer.entity_classifier_transformers import EntityClassifierTransformers

class EntityExtractor:
    """Модуль для извлечения сущностей и действий"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация экстрактора сущностей"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        # Использование централизованного менеджера моделей
        self.model_manager = ModelManager()
        
        # Инициализация pymorphy2 для нормализации
        self.morph_analyzer = self.model_manager.get_morphological_analyzer(data_path)
        self.pymorphy = self.morph_analyzer.pymorph
        
        # Кэш для лемм, чтобы избежать повторных вызовов pymorphy
        self.lemma_cache = {}
        
        # Инициализация анализатора фраз для нормализации
        self.phrase_analyzer = PhraseAnalyzer(data_path)
        
        # Инициализация классификатора сущностей
        try:
            self.entity_classifier = EntityClassifierTransformers()
            self.logger.info("Классификатор сущностей успешно инициализирован")
        except Exception as e:
            self.logger.warning(f"Не удалось инициализировать классификатор сущностей: {e}")
            self.entity_classifier = None
    
    def _normalize_entity_text(self, text: str, main_word: str = None) -> str:
        """
        Нормализация текста сущности с помощью pyphrasy
        """
        self.logger.debug(f"Нормализуем сущность: '{text}' (главное слово: {main_word})")
        normalized = self.phrase_analyzer.normalize_entity(text, main_word)
        if normalized != text:
            self.logger.debug(f"Нормализована сущность: '{text}' -> '{normalized}'")
        else:
            self.logger.debug(f"Сущность не изменилась: '{text}'")
        return normalized
    
    def _is_action_by_suffix(self, entity_text: str) -> bool:
        """
        Определяет, является ли сущность действием по суффиксам и специальным терминам
        """
        action_suffixes = ACTION_DETECTION_CONFIG["action_suffixes"]
        action_terms = ACTION_DETECTION_CONFIG["action_terms"]
        if entity_text.lower() in action_terms:
            return True
        for suffix in action_suffixes:
            if entity_text.lower().endswith(suffix):
                return True
        return False
    
    def _classify_entity(self, entity_text: str, entity_type: str = None) -> str:
        """
        Классификация нормализованной сущности с помощью EntityClassifier
        
        Args:
            entity_text: Нормализованный текст сущности для классификации
            entity_type: Тип сущности (например, "Noun Group", "Predicate Group", etc.)
            
        Returns:
            str: Категория сущности или None, если классификатор недоступен
        """
        # Сначала проверяем, не является ли это действием по суффиксам
        if self._is_action_by_suffix(entity_text):
            self.logger.debug(f"Сущность '{entity_text}' определена как действие по суффиксу")
            return "action"
        
        if self.entity_classifier is None:
            self.logger.debug("Классификатор сущностей недоступен")
            return None
        
        try:
            # Классифицируем сущность с учетом типа
            if entity_type:
                results = self.entity_classifier.classify_entities(
                    [entity_text], 
                    entity_types=[entity_type], 
                    top_n=1
                )
            else:
                results = self.entity_classifier.classify_entities([entity_text], top_n=1)
            
            if results and results[0]:
                category, score = results[0][0]
                self.logger.debug(f"Классифицирована сущность '{entity_text}' (тип: {entity_type}) как '{category}' (оценка: {score:.4f})")
                return category
            else:
                self.logger.debug(f"Не удалось классифицировать сущность '{entity_text}' (тип: {entity_type})")
                return None
        except Exception as e:
            self.logger.warning(f"Ошибка при классификации сущности '{entity_text}' (тип: {entity_type}): {e}")
            return None
    
    def _normalize_action_text(self, text: str) -> str:
        """
        Нормализация текста действия с помощью pyphrasy
        """
        normalized = self.phrase_analyzer.normalize_action(text)
        if normalized != text:
            self.logger.debug(f"Нормализовано действие: '{text}' -> '{normalized}'")
        return normalized
    
    def step5_extract_entities(self, text: str, processed_entity_tokens: Set[int] = None, gerund_detection_results: Dict = None) -> Dict:
        """Извлечение сущностей и действий"""
        self.logger.debug(f"Анализируем текст в step5_extract_entities: {text[:100]}...")
        
        # Инициализируем множество обработанных токенов сущностей
        if processed_entity_tokens is None:
            processed_entity_tokens = set()
        
        # Создаем множество отглагольных существительных для исключения из NER
        gerund_nouns = set()
        if gerund_detection_results:
            gerund_nouns = set(gerund_detection_results.keys())
            self.logger.debug(f"Найдены отглагольные существительные: {gerund_nouns}")
        
        entities = []
        entity_id_counter = 1
        unique_categorized_entities = {}
        # Проверяем, что текст не пустой
        if not text or not text.strip():
            return {
                'entities': entities,
                'entity_count': len(entities),
                'syntax_data': {
                    'combined_tokens_by_sentence': [],
                    'global_token_index': 0,
                    'processed_entity_tokens': processed_entity_tokens
                }
            }
        sents = list(sentenize(text))
        sent_texts = [[token.text for token in tokenize(sent.text)] for sent in sents if sent.text]
        # Проверяем, что есть предложения для обработки
        if not sent_texts:
            return {
                'entities': entities,
                'entity_count': len(entities),
                'syntax_data': {
                    'combined_tokens_by_sentence': [],
                    'global_token_index': 0,
                    'processed_entity_tokens': processed_entity_tokens
                }
            }
        syntax_markup_iter = self.model_manager.get_syntax().map(sent_texts)
        morph_markup_iter = self.model_manager.get_morph().map(sent_texts)
        ner_markup_iter = self.model_manager.get_ner().map([text])
        ner_annotations = []
        for ner_markup in ner_markup_iter:
            for span in ner_markup.spans:
                span_text = text[span.start:span.stop]
                ner_annotations.append({
                    'text': span_text,
                    'type': span.type,
                    'start': span.start,
                    'stop': span.stop
                })
        processed_global_token_indices = set()
        global_token_index = 0
        combined_tokens_by_sentence = []
        for syntax_markup, morph_markup in zip(syntax_markup_iter, morph_markup_iter):
            combined_tokens = []
            for st, mt in zip(syntax_markup.tokens, morph_markup.tokens):
                combined_tokens.append(SimpleNamespace(
                    id=st.id,
                    text=st.text,
                    head_id=st.head_id,
                    rel=st.rel,
                    pos=mt.pos,
                    feats=mt.feats
                ))
            tokens_in_sentence = len(combined_tokens)
            if tokens_in_sentence == 0:
                continue
            tokens_by_id = {int(t.id): t for t in combined_tokens}
            dependents = {i: [] for i in range(tokens_in_sentence + 1)}
            for t in combined_tokens:
                dependents[int(t.head_id)].append(t)
            # --- ДОБАВЛЕНО: обработка именных сказуемых (root=ADJ + nsubj=NOУN) ---
            for token in combined_tokens:
                current_global_index = global_token_index + int(token.id) - 1
                if current_global_index in processed_global_token_indices:
                    continue
                # Если токен - краткое прилагательное (ADJ, root), ищем nsubj
                if token.pos == 'ADJ' and token.rel == 'root':
                    children = dependents.get(int(token.id), [])
                    nsubj = None
                    for child in children:
                        if child.rel == 'nsubj' and child.pos in ['NOUN', 'PROPN']:
                            nsubj = child
                            break
                    if nsubj:
                        # Проверяем, является ли краткое прилагательное модальным
                        modal_words = self._get_all_modal_words()
                        token_lemma = self._get_lemma(token.text)
                        
                        # Проверяем, есть ли модальные глаголы среди зависимых
                        has_modal_verb = False
                        for child in children:
                            child_lemma = self._get_lemma(child.text)
                            if child.rel == 'aux' or (child.pos == 'VERB' and (child.text in modal_words or child_lemma in modal_words)):
                                has_modal_verb = True
                                break
                        
                        # Проверяем, является ли само краткое прилагательное модальным
                        # Сравниваем и исходное слово, и его лемму
                        is_modal_adjective = (token.text in modal_words or token_lemma in modal_words)
                        
                        # Если есть модальный глагол или само прилагательное модальное, не создаем сущность
                        if has_modal_verb or is_modal_adjective:
                            self.logger.debug(f"Пропускаем создание сущности из-за модальности: {token.text} (лемма: {token_lemma}) + {nsubj.text}")
                            continue
                        
                        # Объединяем root и nsubj в одну сущность
                        phrase_tokens = [nsubj, token]
                        phrase_tokens.sort(key=lambda t: int(t.id))
                        entity_text = ' '.join(t.text for t in phrase_tokens)
                        normalized_text = self._normalize_entity_text(entity_text, nsubj.text)
                        
                        # Классифицируем сущность
                        entity_category = self._classify_entity(normalized_text, "Predicate Group")
                        
                        entity_data = {
                            "id": f"e_{entity_id_counter}",
                            "text": entity_text,
                            "normalized_text": normalized_text,
                            "type": "Predicate Group"
                        }
                        
                        # Добавляем категорию, если классификация прошла успешно
                        if entity_category:
                            entity_data["category"] = entity_category
                        entities.append(entity_data)
                        entity_id_counter += 1
                        for t in phrase_tokens:
                            processed_global_token_indices.add(global_token_index + int(t.id) - 1)
                            if t.pos not in ['VERB', 'AUX']:
                                global_token_id = global_token_index + int(t.id) - 1
                                self.logger.debug(f"Добавляем в processed_entity_tokens (Predicate Group, root+subj): {t.text} (id: {global_token_id}, pos: {t.pos})")
                                processed_entity_tokens.add(global_token_id)
                        continue
            # --- КОНЕЦ ДОБАВЛЕНИЯ ---
            for token in combined_tokens:
                current_global_index = global_token_index + int(token.id) - 1
                if current_global_index in processed_global_token_indices:
                    continue
                if token.pos in ['NOUN', 'PROPN', 'NUM']:
                    head = tokens_by_id.get(int(token.head_id))
                    if head and head.pos in ['NOUN', 'PROPN', 'NUM'] and token.rel not in ['root', 'conj']:
                        continue
                    if token.rel in ['advmod', 'obl']:
                        head = tokens_by_id.get(int(token.head_id))
                        if head and head.pos == 'VERB':
                            group_tokens = [token]
                            def collect_all_dependents(root_token, collected_tokens):
                                children = dependents.get(int(root_token.id), [])
                                for child in children:
                                    if child.id not in [t.id for t in collected_tokens]:
                                        collected_tokens.append(child)
                                        collect_all_dependents(child, collected_tokens)
                            collect_all_dependents(token, group_tokens)
                            group_tokens.sort(key=lambda t: int(t.id))
                            entity_text = ' '.join(t.text for t in group_tokens)
                            normalized_text = self._normalize_entity_text(entity_text, token.text)
                            
                            # Классифицируем сущность
                            entity_category = self._classify_entity(normalized_text, "Circumstantial Group")
                            
                            entity_data = {
                                "id": f"e_{entity_id_counter}",
                                "text": entity_text,
                                "normalized_text": normalized_text,
                                "type": "Circumstantial Group"
                            }
                            
                            # Добавляем категорию, если классификация прошла успешно
                            if entity_category:
                                entity_data["category"] = entity_category
                            entities.append(entity_data)
                            entity_id_counter += 1
                            for t in group_tokens:
                                processed_global_token_indices.add(global_token_index + int(t.id) - 1)
                                # Глаголы никогда не добавляем в processed_entity_tokens
                                if t.pos not in ['VERB', 'AUX']:
                                    global_token_id = global_token_index + int(t.id) - 1
                                    self.logger.debug(f"Добавляем в processed_entity_tokens (Circumstantial Group): {t.text} (id: {global_token_id}, pos: {t.pos})")
                                    processed_entity_tokens.add(global_token_id)
                            continue
                    phrase_tokens, normalized_text = collect_and_normalize_phrase_tokens(token)
                    for t in phrase_tokens:
                        processed_global_token_indices.add(global_token_index + int(t.id) - 1)
                        # Глаголы никогда не добавляем в processed_entity_tokens
                        if t.pos not in ['VERB', 'AUX']:
                            global_token_id = global_token_index + int(t.id) - 1
                            self.logger.debug(f"Добавляем в processed_entity_tokens (Predicate Group): {t.text} (id: {global_token_id}, pos: {t.pos})")
                            processed_entity_tokens.add(global_token_id)
                    phrase_tokens.sort(key=lambda t: int(t.id))
                    entity_text = ' '.join(t.text for t in phrase_tokens)
                    category = None
                    
                    # Проверяем, не является ли эта сущность отглагольным существительным
                    is_gerund = False
                    if gerund_nouns:
                        # Проверяем, содержит ли сущность отглагольное существительное
                        for gerund_noun in gerund_nouns:
                            if gerund_noun in entity_text:
                                is_gerund = True
                                self.logger.debug(f"Сущность '{entity_text}' содержит отглагольное существительное '{gerund_noun}' - исключаем из NER")
                                break
                    
                    # Проверяем NER только если это не отглагольное существительное
                    if not is_gerund:
                        for ner_ann in ner_annotations:
                            if (ner_ann['text'] in entity_text or entity_text in ner_ann['text']):
                                category = self._convert_ner_category_to_readable(ner_ann['type'])
                                break
                    
                    is_numeric = any(t.pos == 'NUM' for t in phrase_tokens)
                    entity_type = "Numeric Group" if is_numeric else "Noun Group"
                    if category:
                        existing_key = (category, normalized_text)
                        if existing_key in unique_categorized_entities:
                            continue
                        unique_categorized_entities[existing_key] = f"e_{entity_id_counter}"
                    
                    # Классифицируем сущность только если она НЕ найдена через NER
                    if not category:
                        category = self._classify_entity(normalized_text, entity_type)
                    
                    entity_data = {
                        "id": f"e_{entity_id_counter}",
                        "text": entity_text,
                        "normalized_text": normalized_text,
                        "type": entity_type
                    }
                    if category:
                        entity_data["category"] = category
                    entities.append(entity_data)
                    entity_id_counter += 1
            for token in combined_tokens:
                current_global_index = global_token_index + int(token.id) - 1
                if current_global_index in processed_global_token_indices:
                    continue
                if token.pos == 'ADV':
                    head = tokens_by_id.get(int(token.head_id))
                    if head and head.pos == 'VERB':
                        entities.append({
                            "id": f"e_{entity_id_counter}",
                            "text": token.text,
                            "normalized_text": self._normalize_entity_text(token.text, token.text),
                            "type": "Adverb"
                        })
                        entity_id_counter += 1
                        processed_global_token_indices.add(current_global_index)
                        self.logger.debug(f"Добавляем в processed_entity_tokens (Adverb): {token.text} (id: {current_global_index}, pos: {token.pos})")
                        processed_entity_tokens.add(current_global_index)
            global_token_index += tokens_in_sentence
            combined_tokens_by_sentence.append(combined_tokens)
        entities = self._merge_duplicate_entities(entities)
        
        # Преобразуем SimpleNamespace объекты в словари для JSON сериализации
        serializable_combined_tokens = []
        for sentence_tokens in combined_tokens_by_sentence:
            serializable_sentence = []
            for token in sentence_tokens:
                serializable_token = {
                    'id': token.id,
                    'text': token.text,
                    'head_id': token.head_id,
                    'rel': token.rel,
                    'pos': token.pos,
                    'feats': dict(token.feats) if hasattr(token.feats, '__dict__') else token.feats
                }
                serializable_sentence.append(serializable_token)
            serializable_combined_tokens.append(serializable_sentence)
        
        return {
            'entities': entities,
            'entity_count': len(entities),
            'syntax_data': {
                'combined_tokens_by_sentence': serializable_combined_tokens,
                'global_token_index': global_token_index,
                'processed_entity_tokens': list(processed_entity_tokens)  # Преобразуем set в list
            }
        }
    
    def _merge_duplicate_entities(self, entities: List[Dict]) -> List[Dict]:
        """
        Объединение дублирующихся сущностей по алгоритму:
        1. Если есть две сущности с одним главным категорированным словом, но разными второстепенными словами - это разные сущности
        2. Если есть две сущности, у которых совпадают главные категорированные слова, и в одной из них только одно слово - это одна и та же сущность
        """
        if not entities:
            return entities
        
        # Группируем по нормализованному тексту
        normalized_groups = {}
        for entity in entities:
            normalized_text = entity.get('normalized_text', entity['text'])
            if normalized_text not in normalized_groups:
                normalized_groups[normalized_text] = []
            normalized_groups[normalized_text].append(entity)
        
        merged_entities = []
        
        # Обрабатываем каждую группу
        for normalized_text, group in normalized_groups.items():
            if len(group) == 1:
                # Одна сущность с этим нормализованным текстом
                merged_entities.append(group[0])
            else:
                # Несколько сущностей с одним нормализованным текстом
                # Находим самую длинную (с дополнительными словами)
                longest_entity = max(group, key=lambda x: len(x['text'].split()))
                merged_entities.append(longest_entity)
                self.logger.debug(f"Объединили дублирующиеся сущности: {[e['text'] for e in group]} -> {longest_entity['text']}")
        
        return merged_entities
    
    def extract_entities_from_processed_text(self, text: str, gerund_detection_results: Dict = None) -> Dict:
        """Извлечение сущностей и действий из обработанного текста."""
        self.logger.info("Извлечение сущностей и действий...")
        return self.step5_extract_entities(text, gerund_detection_results=gerund_detection_results)

    def collect_tokens_with_entity_ids(self, text: str, entities: List[Dict], actions: List[Dict]) -> List[Dict]:
        """Сбор всех токенов с их идентификаторами сущностей и действий."""
        all_tokens = []
        token_id_counter = 1
        
        # Проверяем, что текст не пустой
        if not text or not text.strip():
            return all_tokens
        
        sents = list(sentenize(text))
        sent_texts = [[token.text for token in tokenize(sent.text)] for sent in sents if sent.text]
        
        # Проверяем, что есть предложения для обработки
        if not sent_texts:
            return all_tokens
        
        morph_markup_iter = self.model_manager.get_morph().map(sent_texts)
        
        # Создаем словари для сопоставления по исходному и нормализованному тексту
        entity_texts = {entity['text']: entity['id'] for entity in entities}
        entity_normalized_texts = {entity.get('normalized_text', entity['text']): entity['id'] for entity in entities}
        
        # Создаем словарь для быстрого поиска сущностей по отдельным словам
        entity_word_mapping = {}
        for entity in entities:
            entity_words = entity['text'].split()
            for word in entity_words:
                # Нормализуем слово для сравнения (приводим к нижнему регистру)
                normalized_word = word.lower()
                if normalized_word not in entity_word_mapping:
                    entity_word_mapping[normalized_word] = []
                entity_word_mapping[normalized_word].append(entity['id'])
        
        action_texts = {action['text']: action['id'] for action in actions}
        action_normalized_texts = {action.get('normalized_text', action['text']): action['id'] for action in actions}
        
        # Создаем словарь для поиска действий по отдельным словам
        action_word_mapping = {}
        for action in actions:
            action_words = action['text'].split()
            for word in action_words:
                # Нормализуем слово для сравнения (приводим к нижнему регистру)
                normalized_word = word.lower()
                if normalized_word not in action_word_mapping:
                    action_word_mapping[normalized_word] = []
                action_word_mapping[normalized_word].append(action['id'])
        
        for morph_markup in morph_markup_iter:
            for token in morph_markup.tokens:
                token_data = {
                    'id': f"t_{token_id_counter}",
                    'text': token.text,
                    'pos': token.pos,
                    'morph_features': dict(token.feats),
                    'entity_id': None,
                    'action_id': None
                }
                
                # Сначала проверяем по исходному тексту
                for entity_text, entity_id in entity_texts.items():
                    if token.text in entity_text.split():
                        token_data['entity_id'] = entity_id
                        break
                
                # Если не нашли, проверяем по нормализованному тексту
                if token_data['entity_id'] is None:
                    for entity_normalized_text, entity_id in entity_normalized_texts.items():
                        if token.text in entity_normalized_text.split():
                            token_data['entity_id'] = entity_id
                            break
                
                # Если все еще не нашли, проверяем по отдельным словам
                if token_data['entity_id'] is None:
                    normalized_token = token.text.lower()
                    if normalized_token in entity_word_mapping:
                        # Берем первую найденную сущность (обычно самую подходящую)
                        token_data['entity_id'] = entity_word_mapping[normalized_token][0]
                
                # Аналогично для действий
                for action_text, action_id in action_texts.items():
                    if token.text in action_text.split():
                        token_data['action_id'] = action_id
                        break
                
                if token_data['action_id'] is None:
                    for action_normalized_text, action_id in action_normalized_texts.items():
                        if token.text in action_normalized_text.split():
                            token_data['action_id'] = action_id
                            break
                
                # Если все еще не нашли действие, проверяем по отдельным словам
                if token_data['action_id'] is None:
                    normalized_token = token.text.lower()
                    if normalized_token in action_word_mapping:
                        # Берем первую найденное действие (обычно самое подходящее)
                        token_data['action_id'] = action_word_mapping[normalized_token][0]
                
                all_tokens.append(token_data)
                token_id_counter += 1
        
        return all_tokens

    def step5_extract_actions(self, text: str, processed_entity_tokens: Set[int] = None) -> Dict:
        """
        Извлекает действия из текста
        """
        self.logger.debug(f"Начинаем извлечение действий. Текст: {text[:100]}...")
        self.logger.debug(f"Обработанные токены сущностей: {processed_entity_tokens}")
        
        actions = []
        action_id_counter = 1
        
        # Инициализируем множество обработанных токенов сущностей
        if processed_entity_tokens is None:
            processed_entity_tokens = set()
        
        # Проверяем, что текст не пустой
        if not text or not text.strip():
            self.logger.debug("Текст пустой, возвращаем пустой список действий")
            return {
                'actions': actions,
                'action_count': len(actions),
                'syntax_data': {
                    'combined_tokens_by_sentence': [],
                    'global_token_index': 0,
                    'processed_action_tokens': processed_entity_tokens
                }
            }
        
        sents = list(sentenize(text))
        sent_texts = [[token.text for token in tokenize(sent.text)] for sent in sents if sent.text]
        
        # Проверяем, что есть предложения для обработки
        if not sent_texts:
            self.logger.debug("Нет предложений для обработки")
            return {
                'actions': actions,
                'action_count': len(actions),
                'syntax_data': {
                    'combined_tokens_by_sentence': [],
                    'global_token_index': 0,
                    'processed_action_tokens': processed_entity_tokens
                }
            }
        
        self.logger.debug(f"Обрабатываем {len(sent_texts)} предложений")
        
        syntax_markup_iter = self.model_manager.get_syntax().map(sent_texts)
        morph_markup_iter = self.model_manager.get_morph().map(sent_texts)

        global_token_index = 0  # Добавляем счетчик глобальных токенов
        combined_tokens_by_sentence = []  # Добавляем список токенов по предложениям

        for sent_idx, (syntax_markup, morph_markup) in enumerate(zip(syntax_markup_iter, morph_markup_iter)):
            self.logger.debug(f"Обрабатываем предложение {sent_idx + 1}")
            
            combined_tokens = []
            for st, mt in zip(syntax_markup.tokens, morph_markup.tokens):
                combined_tokens.append(SimpleNamespace(
                    id=st.id,
                    text=st.text,
                    head_id=st.head_id,
                    rel=st.rel,
                    pos=mt.pos,
                    feats=mt.feats
                ))

            tokens_in_sentence = len(combined_tokens)
            if tokens_in_sentence == 0:
                continue

            self.logger.debug(f"Токены в предложении: {[(t.id, t.text, t.pos) for t in combined_tokens]}")

            tokens_by_id = {int(t.id): t for t in combined_tokens}
            dependents = {i: [] for i in range(tokens_in_sentence + 1)}
            for t in combined_tokens:
                dependents[int(t.head_id)].append(t)

            def collect_action_phrase_tokens(root_token):
                """
                Собирает глагольную фразу вокруг главного глагола
                """
                action_tokens = [root_token]
                children = dependents.get(int(root_token.id), [])
                
                self.logger.debug(f"Собираем действия для глагола: {root_token.text}")
                
                for child in children:
                    # Пропускаем токены, которые уже обработаны как сущности
                    # Используем глобальный ID токена
                    token_id = global_token_index + int(child.id) - 1
                    if token_id in processed_entity_tokens:
                        self.logger.debug(f"  Пропускаем уже обработанную сущность: {child.text}")
                        continue
                        
                    # Включаем обстоятельства образа действия (obl) только если они связаны исключительно с предлогами
                    if child.rel == 'obl':
                        # Проверяем, есть ли у обстоятельства зависимости кроме предлогов
                        obl_children = dependents.get(int(child.id), [])
                        has_other_dependencies = any(c.rel not in ['case'] for c in obl_children)
                        
                        if not has_other_dependencies:
                            # Обстоятельство связано только с предлогами - включаем
                            self.logger.debug(f"  Добавляем обстоятельство только с предлогами: {child.text} (rel: {child.rel})")
                            action_tokens.append(child)
                            # Собираем предлоги от обстоятельства
                            for grandchild in obl_children:
                                if grandchild.rel == 'case':
                                    self.logger.debug(f"    Добавляем предлог: {grandchild.text} (rel: {grandchild.rel})")
                                    action_tokens.append(grandchild)
                        else:
                            # Обстоятельство с другими зависимостями - исключаем
                            self.logger.debug(f"  Пропускаем обстоятельство с другими зависимостями: {child.text} (rel: {child.rel})")
                    # Для остальных зависимостей исключаем существительные
                    elif child.rel in ['advmod', 'xcomp', 'aux', 'cop'] and child.pos not in ['NOUN', 'PROPN']:
                        self.logger.debug(f"  Добавляем зависимое: {child.text} (rel: {child.rel}, pos: {child.pos})")
                        action_tokens.append(child)
                        # Рекурсивно собираем зависимые от дочерних токенов
                        child_children = dependents.get(int(child.id), [])
                        for grandchild in child_children:
                            if grandchild.rel in ['advmod', 'xcomp', 'aux', 'cop'] and grandchild.pos not in ['NOUN', 'PROPN']:
                                self.logger.debug(f"    Добавляем зависимое от зависимого: {grandchild.text} (rel: {grandchild.rel}, pos: {grandchild.pos})")
                                action_tokens.append(grandchild)
                    else:
                        self.logger.debug(f"  Пропускаем: {child.text} (rel: {child.rel}, pos: {child.pos})")
                
                # Убираем агрессивную логику добавления соседних токенов
                # Оставляем только синтаксически связанные токены
                
                # Сортируем по позиции в предложении
                action_tokens.sort(key=lambda t: int(t.id))
                self.logger.debug(f"Итоговые токены действия: {[t.text for t in action_tokens]}")
                return action_tokens

            # Извлекаем действия
            processed_action_tokens = set()
            
            # Сначала обрабатываем модальные конструкции типа "поэтому можно сказать"
            for token in combined_tokens:
                if token.id in processed_action_tokens:
                    continue
                
                # Пропускаем токены, которые уже обработаны как сущности
                # Используем глобальный ID токена
                token_id = global_token_index + int(token.id) - 1
                if token_id in processed_entity_tokens:
                    continue
                
                # Ищем только модальные наречия (не глаголы!)
                if token.pos == 'ADV' and token.text in ['можно', 'нужно', 'нельзя', 'должно', 'стоит']:
                    
                    # Ищем глагол, который зависит от этого модального наречия
                    modal_children = dependents.get(int(token.id), [])
                    for modal_child in modal_children:
                        if modal_child.pos == 'VERB' and modal_child.rel in ['csubj', 'xcomp']:
                            # Собираем всю модальную конструкцию
                            modal_tokens = [token, modal_child]
                            
                            # Ищем наречия, которые относятся к модальному наречию
                            for other_token in combined_tokens:
                                if other_token.head_id == token.id and other_token.rel == 'advmod' and other_token.pos == 'ADV':
                                    modal_tokens.append(other_token)
                            
                            # Ищем обстоятельства, которые относятся к глаголу в модальной конструкции
                            verb_children = dependents.get(int(modal_child.id), [])
                            for verb_child in verb_children:
                                if verb_child.rel == 'obl':
                                    modal_tokens.append(verb_child)
                                    # Собираем зависимые от обстоятельства (например, предлоги)
                                    obl_children = dependents.get(int(verb_child.id), [])
                                    for obl_child in obl_children:
                                        if obl_child.rel in ['case', 'advmod']:
                                            modal_tokens.append(obl_child)
                            
                            # Отмечаем все токены как обработанные
                            for t in modal_tokens:
                                processed_action_tokens.add(t.id)
                            
                            modal_tokens.sort(key=lambda t: int(t.id))
                            action_text = ' '.join(t.text for t in modal_tokens)
                            
                            actions.append({
                                "id": f"a_{action_id_counter}",
                                "text": action_text,
                                "normalized_text": self._normalize_action_text(action_text),
                                "pos": "VERB",
                                "morph_features": dict(modal_child.feats)
                            })
                            action_id_counter += 1
                            break
            
            # Затем обрабатываем связочные конструкции типа "был очень доволен"
            for token in combined_tokens:
                if token.id in processed_action_tokens:
                    continue
                
                # Пропускаем токены, которые уже обработаны как сущности
                # Используем глобальный ID токена
                token_id = global_token_index + int(token.id) - 1
                if token_id in processed_entity_tokens:
                    continue
                
                # Ищем краткие прилагательные, которые имеют связочные глаголы
                if token.pos == 'ADJ' and 'Variant' in token.feats and token.feats['Variant'] == 'Short':
                    # Ищем связочные глаголы, зависящие от этого прилагательного
                    children = dependents.get(int(token.id), [])
                    copula_aux = None
                    for child in children:
                        if child.pos == 'AUX' and child.rel == 'cop':
                            copula_aux = child
                            break
                    
                    if copula_aux:
                        # Собираем связочную конструкцию
                        copula_tokens = [token, copula_aux]
                        
                        # Ищем наречия, зависящие от прилагательного
                        for adj_child in children:
                            if adj_child.rel == 'advmod' and adj_child.pos == 'ADV':
                                copula_tokens.append(adj_child)
                        
                        # Отмечаем все токены как обработанные
                        for t in copula_tokens:
                            processed_action_tokens.add(t.id)
                        
                        copula_tokens.sort(key=lambda t: int(t.id))
                        action_text = ' '.join(t.text for t in copula_tokens)
                        
                        actions.append({
                            "id": f"a_{action_id_counter}",
                            "text": action_text,
                            "normalized_text": self._normalize_action_text(action_text),
                            "pos": "VERB",
                            "morph_features": dict(copula_aux.feats)
                        })
                        action_id_counter += 1
            
            # Затем обрабатываем обычные глаголы
            for token in combined_tokens:
                if token.id in processed_action_tokens:
                    self.logger.debug(f"Токен {token.text} уже обработан как действие")
                    continue
                
                # Пропускаем токены, которые уже обработаны как сущности
                # Используем глобальный ID токена
                token_id = global_token_index + int(token.id) - 1
                if token_id in processed_entity_tokens:
                    self.logger.debug(f"Токен {token.text} (id: {token_id}) уже обработан как сущность, пропускаем")
                    continue
                    
                # Проверяем, является ли токен глаголом или модальным кратким прилагательным
                if (token.pos == 'VERB' or token.pos == 'AUX' or 
                    (token.pos == 'ADJ' and 'VerbForm' in token.feats) or
                    (token.pos == 'ADJ' and 'Variant' in token.feats and token.feats['Variant'] == 'Short' and 
                     self._is_modal_adjective(token.text))):
                    
                    self.logger.debug(f"Найден глагол: {token.text} (pos: {token.pos}, id: {token_id})")
                    
                    # Собираем глагольную фразу
                    action_tokens = collect_action_phrase_tokens(token)
                    
                    # Отмечаем все токены как обработанные
                    for t in action_tokens:
                        processed_action_tokens.add(t.id)
                    
                    action_text = ' '.join(t.text for t in action_tokens)
                    
                    # Определяем основную часть речи
                    if any(t.pos in ['VERB', 'AUX'] for t in action_tokens):
                        main_pos = 'VERB'
                    elif any(t.pos == 'ADJ' for t in action_tokens):
                        main_pos = 'ADJ'
                    else:
                        main_pos = 'ADV'
                    
                    # Нормализуем текст действия
                    normalized_action_text = self._normalize_action_text(action_text)
                    
                    # Анализируем модальность и фазовый аспект
                    aux_features = self._extract_aux_features(token, combined_tokens)
                    
                    self.logger.debug(f"Добавляем действие: {action_text} -> {normalized_action_text}")
                    
                    action_data = {
                        "id": f"a_{action_id_counter}",
                        "text": action_text,
                        "normalized_text": normalized_action_text,
                        "pos": main_pos,
                        "morph_features": dict(action_tokens[0].feats)
                    }
                    
                    # Добавляем модальность и фазовый аспект, если найдены
                    if aux_features:
                        if aux_features.get('modality'):
                            action_data['modality'] = aux_features['modality']
                        if aux_features.get('phase_aspect'):
                            action_data['phase_aspect'] = aux_features['phase_aspect']
                        if aux_features.get('aux_verbs'):
                            action_data['aux_verbs'] = aux_features['aux_verbs']
                    
                    actions.append(action_data)
                    action_id_counter += 1
                else:
                    self.logger.debug(f"Токен {token.text} (pos: {token.pos}) не является глаголом")

            global_token_index += tokens_in_sentence  # Увеличиваем счетчик глобальных токенов
            combined_tokens_by_sentence.append(combined_tokens)

        self.logger.debug(f"Извлечение действий завершено. Найдено действий: {len(actions)}")
        
        # Преобразуем SimpleNamespace объекты в словари для JSON сериализации
        serializable_combined_tokens = []
        for sentence_tokens in combined_tokens_by_sentence:
            serializable_sentence = []
            for token in sentence_tokens:
                serializable_token = {
                    'id': token.id,
                    'text': token.text,
                    'head_id': token.head_id,
                    'rel': token.rel,
                    'pos': token.pos,
                    'feats': dict(token.feats) if hasattr(token.feats, '__dict__') else token.feats
                }
                serializable_sentence.append(serializable_token)
            serializable_combined_tokens.append(serializable_sentence)
        
        return {
            'actions': actions,
            'action_count': len(actions),
            'syntax_data': {
                'combined_tokens_by_sentence': serializable_combined_tokens,
                'global_token_index': global_token_index,
                'processed_action_tokens': list(processed_action_tokens)  # Преобразуем set в list
            }
        }
    
    def step7_analyze_unassigned_tokens(self, text: str, entities: List[Dict], actions: List[Dict]) -> Dict:
        """
        Анализирует токены, которые не попали ни в сущности, ни в действия
        Возвращает только pos_groups как индикатор успешной работы системы
        """
        # Сначала собираем все токены с их назначениями
        all_tokens = self.collect_tokens_with_entity_ids(text, entities, actions)
        
        # Находим не назначенные токены
        unassigned_tokens = []
        for token in all_tokens:
            if token['entity_id'] is None and token['action_id'] is None:
                unassigned_tokens.append({
                    'id': token['id'],
                    'text': token['text'],
                    'pos': token['pos'],
                    'morph_features': token['morph_features']
                })
        
        # Группируем по частям речи
        pos_groups = {}
        for token in unassigned_tokens:
            pos = token['pos']
            if pos not in pos_groups:
                pos_groups[pos] = []
            pos_groups[pos].append(token)
        
        # Проверяем успех: этап считается успешным, если неиспользованные токены - только пунктуация и союзы
        allowed_unassigned_pos = {'PUNCT', 'SCONJ', 'CCONJ', 'PART'}
        unassigned_pos = set(pos_groups.keys())
        is_success = unassigned_pos.issubset(allowed_unassigned_pos)
        
        # Возвращаем структуру с флагами успеха
        return {
            'completed': True,
            'success': is_success,
            'result': {
                'pos_groups': pos_groups
            }
        }
    
    def _analyze_unassigned_reasons(self, pos: str, tokens: List[Dict], all_tokens: List[Dict]) -> List[str]:
        """
        Анализирует возможные причины, почему токены не были назначены
        """
        reasons = []
        
        if pos == 'ADP':  # Предлоги
            reasons.append("Предлоги обычно не включаются в сущности или действия")
        elif pos == 'PUNCT':  # Знаки препинания
            reasons.append("Знаки препинания не включаются в анализ")
        elif pos == 'SCONJ':  # Подчинительные союзы
            reasons.append("Подчинительные союзы не включаются в анализ")
        elif pos == 'CCONJ':  # Сочинительные союзы
            reasons.append("Сочинительные союзы не включаются в анализ")
        elif pos == 'PART':  # Частицы
            reasons.append("Частицы обычно не включаются в анализ")
        elif pos == 'ADJ':  # Прилагательные
            reasons.append("Прилагательные могут быть не включены, если не связаны с существительными")
        elif pos == 'NOUN':  # Существительные
            reasons.append("Существительные могут быть не включены, если являются обстоятельствами или дополнениями")
        elif pos == 'ADV':  # Наречия
            reasons.append("Наречия могут быть не включены, если не связаны с глаголами")
        elif pos == 'VERB':  # Глаголы
            reasons.append("Глаголы могут быть не включены, если не являются основными действиями")
        else:
            reasons.append(f"Часть речи {pos} не обрабатывается стандартными правилами")
        
        return reasons

    def _get_processed_entity_tokens(self, processed_text: Dict) -> Set[int]:
        """
        Возвращает множество ID токенов, которые уже обработаны как сущности.
        
        Args:
            processed_text: Результат обработки текста с сущностями
            
        Returns:
            Set[int]: Множество ID токенов, которые уже являются сущностями
        """
        processed_tokens = set()
        
        if 'entities' in processed_text:
            for entity in processed_text['entities']:
                # Добавляем ID главного токена сущности
                if 'token_id' in entity:
                    processed_tokens.add(entity['token_id'])
        
        return processed_tokens

    def _get_lemma(self, token_text: str) -> str:
        """
        Получает лемму токена с кэшированием
        """
        if token_text in self.lemma_cache:
            return self.lemma_cache[token_text]
        
        parsed = self.pymorphy.parse(token_text)
        if parsed:
            lemma = parsed[0].normal_form
            self.lemma_cache[token_text] = lemma
            self.logger.debug(f"Лемма для '{token_text}': '{lemma}'")
            return lemma
        self.logger.debug(f"Не удалось получить лемму для '{token_text}', возвращаем исходный текст")
        return token_text

    def _extract_aux_features(self, action_token, combined_tokens) -> Dict:
        """
        Извлекает признаки вспомогательных глаголов (aux)
        """
        aux_verbs = []
        phase_aspect = None
        modality = None
        
        for token in combined_tokens:
            if token.head_id == action_token.id and token.rel == 'aux':
                aux_verbs.append(token.text)
                
                # Нормализуем слово в зависимости от части речи
                if token.pos == 'ADJ' and 'Variant' in token.feats and token.feats['Variant'] == 'Short':
                    # Для кратких прилагательных приводим к мужскому роду единственного числа
                    normalized_word = self._get_short_masc_sing_form(token.text)
                else:
                    # Для остальных слов используем лемму
                    normalized_word = self._get_lemma(token.text)
                
                # Определяем фазовый аспект
                for aspect_type, lemmas in MODALITY_CONFIG.items():
                    if aspect_type in ['inchoative', 'durative', 'terminative']:
                        if normalized_word in lemmas:
                            phase_aspect = aspect_type
                            break
                
                # Определяем модальность
                for modality_type, lemmas in MODALITY_CONFIG.items():
                    if modality_type in ['obligation', 'possibility', 'desire', 'readiness']:
                        if normalized_word in lemmas:
                            modality = modality_type
                            break
        
        if aux_verbs:
            return {
                'aux_verbs': aux_verbs,
                'phase_aspect': phase_aspect,
                'modality': modality
            }
        
        return None

    def _is_modal_adjective(self, word: str) -> bool:
        """
        Проверяет, является ли слово модальным прилагательным, приводя к краткой форме мужского рода единственного числа
        """
        modal_adjectives = MODALITY_CONFIG.get('modal_adjectives', set())
        normalized_word = self._get_short_masc_sing_form(word)
        return normalized_word in modal_adjectives

    def _get_short_masc_sing_form(self, word: str) -> str:
        """
        Приводит краткое прилагательное к мужскому роду единственного числа
        """
        parsed = self.pymorphy.parse(word)
        for variant in parsed:
            if 'ADJS' in variant.tag:
                inflected = variant.inflect({'masc', 'sing'})
                if inflected:
                    self.logger.debug(f"Нормализовали '{word}' к краткой форме мужского рода: '{inflected.word}'")
                    return inflected.word
        self.logger.debug(f"Не удалось нормализовать '{word}' к краткой форме мужского рода, возвращаем '{word.lower()}'")
        return word.lower()

    def _get_all_modal_words(self) -> set:
        """
        Возвращает объединение всех модальных слов из конфигурации
        """
        all_modal_words = set()
        for modality_type in ['obligation', 'possibility', 'desire', 'readiness']:
            if modality_type in MODALITY_CONFIG:
                all_modal_words.update(MODALITY_CONFIG[modality_type])
        
        # Добавляем модальные прилагательные
        if 'modal_adjectives' in MODALITY_CONFIG:
            all_modal_words.update(MODALITY_CONFIG['modal_adjectives'])
        
        return all_modal_words

    def _convert_simple_namespace_to_dict(self, obj):
        """
        Преобразует объект SimpleNamespace в словарь для JSON сериализации
        """
        if hasattr(obj, '__dict__'):
            result = {}
            for key, value in obj.__dict__.items():
                if isinstance(value, list):
                    result[key] = [self._convert_simple_namespace_to_dict(item) for item in value]
                elif hasattr(value, '__dict__'):
                    result[key] = self._convert_simple_namespace_to_dict(value)
                else:
                    result[key] = value
            return result
        elif isinstance(obj, list):
            return [self._convert_simple_namespace_to_dict(item) for item in obj]
        else:
            return obj

    def _convert_ner_category_to_readable(self, ner_category: str) -> str:
        """
        Преобразует NER категории в понятные названия для LLM
        
        Args:
            ner_category: Категория от NER (PER, ORG, LOC, etc.)
            
        Returns:
            Понятное название категории
        """
        return NER_TO_READABLE_MAPPING.get(ner_category, ner_category)
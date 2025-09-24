"""
Этап 9: Сборка сущностей из токенов
"""

import sys
from pathlib import Path
from loguru import logger
from typing import Dict, List, Set, Any
from types import SimpleNamespace

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    EntityBuilderResult
)
from .fragment_base import BaseFragmentStage
from utils.linguistic_analysis_utils import get_linguistic_analysis, get_tokens, get_sentences


class FragmentEntityBuilderStage(BaseFragmentStage):
    """Этап сборки сущностей из токенов с использованием логики EntityBuilder"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.ENTITY_BUILDER)
        self.lemma_cache = {}
        self._init_models()
    
    def _init_models(self):
        """Инициализация моделей для анализа"""
        try:
            # Инициализация pymorphy2 для нормализации
            from src.text_analyzer.model_manager import ModelManager
            self.model_manager = ModelManager()
            self.morph_analyzer = self.model_manager.get_morphological_analyzer('data/')
            self.pymorphy = self.morph_analyzer.pymorph
            
            # Инициализация анализатора фраз для нормализации
            from src.text_analyzer.phrase_analyzer import PhraseAnalyzer
            self.phrase_analyzer = PhraseAnalyzer('data/')
            
            logger.info("Модели для EntityBuilder инициализированы")
            
        except Exception as e:
            logger.warning(f"Ошибка инициализации моделей EntityBuilder: {e}")
            self.model_manager = None
            self.pymorphy = None
            self.phrase_analyzer = None
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Сборка сущностей из токенов"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "entity_builder" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        # Проверяем force_restart
        self._check_and_set_force_restart(state)
        
        # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
        if state.force_restart:
            self._load_previous_stages_from_cache(state)
        
        # Определяем ключ кэша
        cache_key = f"entity_builder:{state.document_id}:{state.global_fragment_number}"
        
        # Проверяем кэш (метод _load_from_cache уже учитывает флаг force_restart)
        cached_result = self._load_from_cache(state, cache_key)
        if cached_result:
            state.entity_builder = EntityBuilderResult(**cached_result)
            state.current_stage = self.stage_name
            self._log_stage_end(state)
            return state
        
        try:
            # Проверяем наличие необходимых данных (используем актуальные результаты)
            if not get_tokens(state):
                self._handle_error(state, Exception("Отсутствуют результаты лингвистического анализа"))
                return state
            
            # Получаем индексы из лингвистического анализа
            linguistic_analysis = get_linguistic_analysis(state)
            tokens_by_global_id = linguistic_analysis.tokens_by_global_id
            
            # Строим сущности из токенов (используем актуальные результаты)
            entities_result = self._build_entities_from_tokens(
                get_tokens(state), 
                get_sentences(state),
                tokens_by_global_id,
                state
            )
            
            # Создаем результат
            result = EntityBuilderResult(
                entities=entities_result['entities'],
                entity_count=entities_result['entity_count'],
                processed_tokens=entities_result['processed_tokens'],
                unprocessed_tokens=entities_result.get('unprocessed_tokens', []),
                entity_types=entities_result.get('entity_types', {}),
                actions=entities_result['actions'],
                action_count=entities_result['action_count'],
                token_entity_mapping=entities_result['token_entity_mapping'],
                token_action_mapping=entities_result['token_action_mapping']
            )
            
            # Сохраняем результат
            state.entity_builder = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            self._save_to_cache(state, cache_key, result.dict())
            
            self._log_stage_end(state)
            logger.info(f"Сборка сущностей завершена: {len(entities_result['entities'])} сущностей")
            
        except Exception as e:
            self._handle_error(state, e)
        
        return state
    
    def _build_entities_from_tokens(self, tokens: List[Dict], sentences: List[Dict], tokens_by_global_id: Dict[int, Dict], state: FragmentProcessingState) -> Dict:
        """Строит сущности и действия из готовых токенов"""
        logger.info("=== Сборка сущностей и действий ===")
        
        # Получаем NER-сущности из лингвистического анализа
        linguistic_analysis = get_linguistic_analysis(state)
        ner_entities = linguistic_analysis.ner_entities if linguistic_analysis else []
        
        # Извлекаем сущности из готовых токенов
        entities_result = self._extract_entities_from_tokens(tokens, sentences, tokens_by_global_id, ner_entities)
        
        # Извлекаем действия из токенов
        actions_result = self._extract_actions_from_tokens(tokens, sentences)
        
        logger.info(f"Сборка сущностей и действий завершена. Создано сущностей: {len(entities_result['entities'])}, действий: {len(actions_result['actions'])}")
        
        # Объединяем все обработанные токены (из сущностей и действий)
        all_processed_tokens = set(entities_result['processed_tokens']) | set(actions_result['processed_tokens'])
        
        # Создаем полный список всех токенов (исключая пунктуацию, символы и союзы)
        all_tokens = set()
        sentences_dict = {i: sent for i, sent in enumerate(sentences)}
        for sentence in sentences_dict.values():
            token_ids = sentence.get('tokens', [])  # Получаем список индексов токенов
            for token_id in token_ids:
                if token_id < len(tokens):
                    token = tokens[token_id]
                    token_global_id = int(token.get('global_id', '1').split('_')[1]) if isinstance(token.get('global_id', '1'), str) and '_' in token.get('global_id', '1') else int(token.get('global_id', '1'))
                    # Исключаем пунктуацию, символы и союзы
                    pos = token.get('pos', '')
                    if pos not in ['PUNCT', 'SYM', 'CCONJ', 'SCONJ']:
                        all_tokens.add(f"t_{token_global_id}")
        
        # Необработанные токены = все токены - обработанные токены
        final_unprocessed_tokens = all_tokens - all_processed_tokens
        
        # Проверяем, есть ли необработанные токены
        if final_unprocessed_tokens:
            error_msg = f"Обнаружены необработанные токены: {sorted(final_unprocessed_tokens)}. Все не-пунктуационные токены должны быть включены в сущности или действия."
            logger.error(error_msg)
            raise ValueError(error_msg)
        else:
            logger.info(f"Все токены успешно обработаны. Обработано токенов: {len(all_processed_tokens)}")
        
        return {
            'entities': entities_result['entities'],
            'entity_count': len(entities_result['entities']),
            'processed_tokens': list(all_processed_tokens),
            'unprocessed_tokens': list(final_unprocessed_tokens),
            'entity_types': entities_result.get('entity_types', {}),
            'actions': actions_result['actions'],
            'action_count': len(actions_result['actions']),
            'token_entity_mapping': entities_result.get('token_entity_mapping', {}),
            'token_action_mapping': actions_result.get('token_action_mapping', {})
        }
    
    def _extract_entities_from_tokens(self, tokens: List[Dict], sentences: List[Dict], tokens_by_global_id: Dict[int, Dict], ner_entities: List[Dict]) -> Dict:
        """Извлекает сущности из готовых токенов (адаптация под логику entities.py)"""
        entities = []
        entity_id_counter = 1
        processed_tokens = set()
        
        # Преобразуем предложения в словарь для удобства
        sentences_dict = {}
        for i, sentence in enumerate(sentences):
            sentences_dict[i] = {
                'text': sentence.get('text', ''),
                'token_ids': sentence.get('tokens', [])
            }
        
        for sentence_id in sorted(sentences_dict.keys()):
            sentence = sentences_dict[sentence_id]
            sentence_tokens = [tokens[token_id] for token_id in sentence['token_ids'] if token_id < len(tokens)]
            sentence_token_objs = []
            
            for token in sentence_tokens:
                token_obj = SimpleNamespace()
                token_obj.id = int(token.get('global_id', '1').split('_')[1]) if isinstance(token.get('global_id', '1'), str) and '_' in token.get('global_id', '1') else int(token.get('global_id', '1'))
                token_obj.text = token['text']
                token_obj.pos = token['pos']
                token_obj.rel = token.get('spacy_dep', '')  # Используем SpaCy зависимости
                
                # Используем SpaCy head для определения правильной зависимости
                spacy_head_idx = token.get('spacy_head')
                if spacy_head_idx is None:
                    raise ValueError(f"spacy_head отсутствует для токена '{token['text']}' - это ошибка в лингвистическом анализе")
                
                # spacy_head содержит индекс токена-головы в SpaCy
                # Нужно найти соответствующий global_id
                head_global_id = None
                head_token = None
                
                # Ищем токен-голову среди всех токенов документа по индексу SpaCy
                # spacy_head_idx - это позиция в списке tokens, поэтому используем его напрямую
                if spacy_head_idx < len(tokens):
                    head_token = tokens[spacy_head_idx]
                    head_global_id = int(head_token.get('global_id', '1').split('_')[1]) if isinstance(head_token.get('global_id', '1'), str) and '_' in head_token.get('global_id', '1') else int(head_token.get('global_id', '1'))
                else:
                    head_token = None
                    head_global_id = None
                
                if head_global_id is None:
                    raise ValueError(f"Не найден токен-голова с spacy_head_idx {spacy_head_idx} для токена '{token['text']}'")
                
                token_obj.head_id = head_global_id
                logger.debug(f"Токен '{token['text']}' теперь зависит от '{head_token['text']}' (spacy_head_idx: {spacy_head_idx} -> global_id: {head_global_id})")
                token_obj.feats = token.get('feats', {})
                token_obj.is_gerund = token.get('is_gerund', False)
                sentence_token_objs.append(token_obj)
            
            tokens_by_id = {t.id: t for t in sentence_token_objs}
            local_to_global_mapping = {}
            for i, t in enumerate(sentence_token_objs):
                local_to_global_mapping[i + 1] = t.id  # Slovnet использует 1-based индексы
            
            for t in sentence_token_objs:
                if t.head_id in local_to_global_mapping:
                    t.head_id = local_to_global_mapping[t.head_id]
            
            dependents = {}
            for t in sentence_token_objs:
                if t.head_id not in dependents:
                    dependents[t.head_id] = []
                dependents[t.head_id].append(t)

            # --- Сначала обрабатываем именные группы (NOUN, PROPN) ---
            for token in sentence_token_objs:
                if f"t_{token.id}" in processed_tokens:
                    continue
                if token.pos in ['NOUN', 'PROPN']:
                    group_tokens = self._collect_entity_group(token, dependents, sentence_token_objs, processed_tokens)
                    if group_tokens:
                        group_tokens.sort(key=lambda t: t.id)
                        
                        # Проверяем наличие двоеточий в группе токенов
                        colon_found = False
                        for t in group_tokens:
                            if t.pos == 'PUNCT' and t.text == ':':
                                colon_found = True
                                break
                        
                        if colon_found:
                            # Обрабатываем двоеточие - разделяем сущность
                            group_tokens = self._handle_colon_in_entity(group_tokens, token, entities, processed_tokens, entity_id_counter, dependents, sentence_token_objs)
                            entity_id_counter += 1
                            
                        
                        entity_text = ' '.join(t.text for t in group_tokens)
                        normalized_text = self._normalize_entity_text(entity_text, token.text)
                        entity_type = "Noun Group"
                        self._add_entity(entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type, token)
                        entity_id_counter += 1
                        continue
            
            # --- Затем обрабатываем действия ---
            for token in sentence_token_objs:
                if f"t_{token.id}" in processed_tokens:
                    continue
                if self._is_action_token(token) and token.pos not in ['VERB', 'AUX']:
                    group_tokens = self._collect_entity_group(token, dependents, sentence_token_objs, processed_tokens)
                    if group_tokens:
                        group_tokens.sort(key=lambda t: t.id)
                        entity_text = ' '.join(t.text for t in group_tokens)
                        normalized_text = self._normalize_entity_text(entity_text, token.text)
                        entity_type = 'action'
                        self._add_entity(entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type, token)
                        entity_id_counter += 1
                        continue
            
            # --- Наконец обрабатываем числовые токены как отдельные сущности ---
            for token in sentence_token_objs:
                if f"t_{token.id}" in processed_tokens:
                    continue
                if token.pos == 'NUM':
                    group_tokens = self._collect_entity_group(token, dependents, sentence_token_objs, processed_tokens)
                    if group_tokens:
                        group_tokens.sort(key=lambda t: t.id)
                        entity_text = ' '.join(t.text for t in group_tokens)
                        normalized_text = self._normalize_entity_text(entity_text, token.text)
                        entity_type = "Numeric Group"
                        self._add_entity(entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type, token)
                        entity_id_counter += 1
                        continue
                
                # Appos-группы и наречия — по старой логике
                result = None
                if token.pos == 'ADV':
                    result = self._try_build_adv_group(token, tokens_by_id, processed_tokens)
                if result:
                    group_tokens, entity_type, main_word = result
                    group_tokens.sort(key=lambda t: t.id)
                    entity_text = ' '.join(t.text for t in group_tokens)
                    normalized_text = self._normalize_entity_text(entity_text, main_word)
                    self._add_entity(entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type, token)
                    entity_id_counter += 1
        
        
#      entities = self._merge_duplicate_entities(entities)
        
        # Подсчитываем типы сущностей
        entity_types = {}
        for entity in entities:
            entity_type = entity.get('type', 'Unknown')
            entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
        
        # Создаем mapping токенов к сущностям
        token_entity_mapping = {}
        for entity in entities:
            root_token_id = entity.get('root_token_id')
            if root_token_id:
                token_entity_mapping[root_token_id] = entity.get('entity_id')
        
        # Сопоставляем NER-сущности с токенами entities
        self._assign_ner_categories_to_entities(entities, ner_entities, tokens)
        
        return {
            'entities': entities,
            'entity_count': len(entities),
            'processed_tokens': list(processed_tokens),
            'entity_types': entity_types,
            'token_entity_mapping': token_entity_mapping
        }

    def _assign_ner_categories_to_entities(self, entities: List[Dict], ner_entities: List[Dict], tokens: List[Dict]):
        """Сопоставляет NER-сущности с токенами entities и добавляет ner_categories"""
        logger.debug(f"Сопоставляем {len(ner_entities)} NER-сущностей с {len(entities)} entities")
        
        for entity in entities:
            entity['ner_categories'] = set()
            
            # Получаем токены этой сущности
            entity_token_ids = entity.get('token_ids', [])
            if not entity_token_ids:
                continue
                
            # Находим позиции токенов в исходном тексте
            entity_start = float('inf')
            entity_end = 0
            
            for token_id in entity_token_ids:
                # Извлекаем индекс токена из token_id (формат: "t_123")
                try:
                    token_index = int(token_id.split('_')[1]) - 1
                    if 0 <= token_index < len(tokens):
                        token = tokens[token_index]
                        # Используем spacy_start/spacy_end из кэша или start/end из памяти
                        token_start = token.get('spacy_start', token.get('start', 0))
                        token_end = token.get('spacy_end', token.get('end', 0))
                        entity_start = min(entity_start, token_start)
                        entity_end = max(entity_end, token_end)
                except (ValueError, IndexError):
                    logger.warning(f"Не удалось извлечь индекс из token_id: {token_id}")
                    continue
            
            # Ищем пересекающиеся NER-сущности
            for ner_entity in ner_entities:
                ner_start = ner_entity.get('start', 0)
                ner_end = ner_entity.get('end', 0)
                
                # Проверяем пересечение
                if (ner_start < entity_end and ner_end > entity_start):
                    # Есть пересечение, добавляем NER-категорию
                    ner_label = ner_entity.get('label', '')
                    entity['ner_categories'].add(ner_label)
                    logger.debug(f"Entity '{entity.get('text', '')}' получила NER-категорию: {ner_label}")
        
        logger.info(f"Сопоставление NER-категорий завершено")

    def _extract_actions_from_tokens(self, tokens: List[Dict], sentences: List[Dict]) -> Dict:
        """Извлекает действия из токенов"""
        actions = []
        action_id_counter = 1
        processed_action_tokens = set()
        
        # Преобразуем предложения в словарь для удобства
        sentences_dict = {}
        for i, sentence in enumerate(sentences):
            sentences_dict[i] = {
                'text': sentence.get('text', ''),
                'token_ids': sentence.get('tokens', [])
            }
        
        for sentence_id in sorted(sentences_dict.keys()):
            sentence = sentences_dict[sentence_id]
            sentence_tokens = [tokens[token_id] for token_id in sentence['token_ids'] if token_id < len(tokens)]
            sentence_token_objs = []
            
            # Создаем токены для текущего предложения
            for token in sentence_tokens:
                token_obj = SimpleNamespace()
                token_obj.id = int(token.get('global_id', '1').split('_')[1]) if isinstance(token.get('global_id', '1'), str) and '_' in token.get('global_id', '1') else int(token.get('global_id', '1'))
                token_obj.text = token['text']
                token_obj.pos = token['pos']
                token_obj.rel = token.get('spacy_dep', '')
                
                # Используем SpaCy head для определения правильной зависимости
                spacy_head_idx = token.get('spacy_head')
                if spacy_head_idx is None:
                    raise ValueError(f"spacy_head отсутствует для токена '{token['text']}' - это ошибка в лингвистическом анализе")
                
                # Находим токен-голову среди всех токенов документа по индексу SpaCy
                # spacy_head_idx - это позиция в списке tokens, поэтому используем его напрямую
                head_global_id = None
                head_token = None
                
                if spacy_head_idx < len(tokens):
                    doc_token = tokens[spacy_head_idx]
                    head_global_id = int(doc_token.get('global_id', '1').split('_')[1]) if isinstance(doc_token.get('global_id', '1'), str) and '_' in doc_token.get('global_id', '1') else int(doc_token.get('global_id', '1'))
                    head_token = SimpleNamespace()
                    head_token.id = head_global_id
                    head_token.text = doc_token['text']
                    head_token.pos = doc_token['pos']
                
                if head_token is None:
                    raise ValueError(f"Не найден токен-голова с индексом {spacy_head_idx} для токена '{token['text']}'")
                
                token_obj.head_id = head_global_id
                token_obj.feats = token.get('feats', {})
                token_obj.is_gerund = token.get('is_gerund', False)
                sentence_token_objs.append(token_obj)
            
            # Создаем словарь токенов по ID для быстрого поиска
            tokens_by_id = {token.id: token for token in sentence_token_objs}
            
            # Ищем действия в предложении
            for token in sentence_token_objs:
                if f"t_{token.id}" in processed_action_tokens:
                    continue
                
                # Проверяем, является ли токен корнем действия
                if self._is_action_root_token(token, tokens_by_id):
                    # Собираем токены для основного действия
                    action_tokens = self._collect_action_tokens(token, tokens_by_id, sentence_token_objs)
                    
                    if action_tokens:
                        action_text = self._build_action_text(action_tokens, token)
                        # Используем лемму SpaCy для normalized_text
                        normalized_text = self._get_spacy_lemma_for_action(action_tokens, token, tokens)
                        action_type = self._get_action_type(token)
                        
                        self._add_action(actions, processed_action_tokens, action_tokens, action_id_counter, 
                                       action_text, normalized_text, action_type, token)
                        action_id_counter += 1
                        
                        # Создаем отдельные записи для глаголов с conj, связанных с текущим корневым токеном
                        for conj_token in sentence_token_objs:
                            if (conj_token.rel == 'conj' and conj_token.head_id == token.id and 
                                f"t_{conj_token.id}" not in processed_action_tokens):
                                # Для conj создаем отдельную запись с собственным текстом
                                conj_text = conj_token.text
                                conj_normalized = self._get_spacy_lemma_for_action([conj_token], conj_token, tokens)
                                conj_type = self._get_action_type(conj_token)
                                
                                self._add_action(actions, processed_action_tokens, [conj_token], action_id_counter, 
                                               conj_text, conj_normalized, conj_type, conj_token)
                                action_id_counter += 1
        
        # Создаем mapping токенов к действиям
        token_action_mapping = {}
        for action in actions:
            root_token_id = action.get('root_token_id')
            if root_token_id:
                token_action_mapping[root_token_id] = action.get('action_id')
        
        return {
            'actions': actions,
            'action_count': len(actions),
            'processed_tokens': list(processed_action_tokens),
            'token_action_mapping': token_action_mapping
        }

    def _is_action_root_token(self, token, tokens_by_id):
        """Определяет, является ли токен корнем действия"""
        # Глаголы с пустой головой (head пустой) - корни предложений
        if token.pos in ['VERB', 'AUX'] and (not token.head_id or token.head_id == token.id):
            return True
        
        # Глаголы с типом связи conj - создаем отдельные записи действий
        if token.pos in ['VERB', 'AUX'] and token.rel == 'conj':
            return True
        
        # Причастия и деепричастия - всегда считаем корнями действий
        if token.pos in ['VERB']:  # В SpaCy причастия и деепричастия помечаются как VERB
            # Дополнительная проверка на причастие/деепричастие по морфологическим признакам
            # Пока используем простую логику: если глагол не является корнем предложения
            if token.rel in ['acl', 'advcl']:  # причастный оборот, деепричастный оборот
                return True
        
        return False

    def _collect_action_tokens(self, root_token, tokens_by_id, sentence_token_objs):
        """Собирает токены для действия, используя логику сбора сущностей"""
        # Создаем словарь зависимостей как в методе сбора сущностей
        dependents = {}
        for token in sentence_token_objs:
            if token.head_id not in dependents:
                dependents[token.head_id] = []
            dependents[token.head_id].append(token)
        
        # Используем существующий метод сбора групп токенов
        action_tokens = self._collect_entity_group(root_token, dependents, sentence_token_objs, set())
        
        # Фильтруем токены для действий
        filtered_tokens = [root_token]
        for token in action_tokens:
            if token.id != root_token.id:
                # Для глаголов включаем только определенные типы зависимых
                if root_token.pos in ['VERB', 'AUX']:
                    if (token.pos in ['VERB', 'AUX', 'PART'] or token.rel in ['aux', 'auxpass']) and token.rel != 'conj':
                        filtered_tokens.append(token)
                else:
                    # Для причастий и деепричастий включаем все зависимые
                    filtered_tokens.append(token)
        
        return filtered_tokens

    def _collect_entity_group(self, root_token, dependents, sentence_token_objs, processed_tokens):
        """Собирает группу токенов для сущности рекурсивно"""
        group_tokens = [root_token]
        visited = set()
        
        def collect_recursive(token):
            if token.id in visited:
                return
            visited.add(token.id)
            
            # Собираем всех зависимых от текущего токена
            if token.id in dependents:
                for dependent in dependents[token.id]:
                    if f"t_{dependent.id}" not in processed_tokens:
                        # Проверяем, не нужно ли оборвать цепочку сбора
                        if self._should_break_collection_chain(dependent):
                            group_tokens.append(dependent)
                            # НЕ продолжаем рекурсию - обрываем цепочку
                        else:
                            group_tokens.append(dependent)
                            collect_recursive(dependent)
        
        collect_recursive(root_token)
        return group_tokens

    def _should_break_collection_chain(self, token):
        """Определяет, нужно ли оборвать цепочку сбора на данном токене"""
        # Обрываем цепочку на токенах с признаком is_action
        if hasattr(token, 'is_action') and token.is_action:
            return True
        
        # Обрываем цепочку на причастиях и деепричастиях
        if token.pos == 'VERB':
            # Проверяем морфологические признаки для определения причастий/деепричастий
            feats = getattr(token, 'feats', {})
            if isinstance(feats, dict):
                verb_form = feats.get('VerbForm', '')
                if verb_form in ['Part', 'Ger']:  # Причастие или деепричастие
                    return True
            # Также проверяем по типу связи
            if token.rel in ['acl', 'advcl']:  # причастный оборот, деепричастный оборот
                return True
        
        return False

    def _build_action_text(self, action_tokens, root_token):
        """Формирует текст действия"""
        # Сортируем токены по ID
        action_tokens.sort(key=lambda t: t.id)
        return ' '.join(t.text for t in action_tokens)

    def _get_action_type(self, token):
        """Определяет тип действия"""
        if token.pos in ['VERB', 'AUX']:
            if not token.head_id or token.head_id == token.id:
                return "Main Verb"  # Основной глагол предложения
            elif token.rel == 'conj':
                return "Conjugated Verb"  # Связанный глагол
            else:
                return "Auxiliary Verb"  # Вспомогательный глагол
        else:
            return "Participle/Gerund"  # Причастие/деепричастие

    def _get_spacy_lemma_for_action(self, action_tokens, root_token, sentence_tokens):
        """Получает лемму SpaCy для действия"""
        # Ищем исходные данные токена для получения леммы корневого токена
        for token_data in sentence_tokens:
            token_global_id = int(token_data.get('global_id', '1').split('_')[1]) if isinstance(token_data.get('global_id', '1'), str) and '_' in token_data.get('global_id', '1') else int(token_data.get('global_id', '1'))
            if token_global_id == root_token.id:
                lemma = token_data.get('lemma', root_token.text)
                return lemma.lower()
        
        # Если не нашли, возвращаем текст в нижнем регистре
        return root_token.text.lower()

    def _add_action(self, actions, processed_tokens, action_tokens, action_id_counter, action_text, normalized_text, action_type, root_token=None):
        """Добавляет действие в список"""
        action_id = f"a_{action_id_counter}"
        
        action_data = {
            "action_id": action_id,
            "id": action_id,  # Оставляем для совместимости
            "text": action_text,
            "normalized_text": normalized_text,
            "type": action_type,
            "token_ids": [f"t_{t.id}" for t in action_tokens],
            "root_token_id": f"t_{root_token.id}" if root_token else None,
            "root_token_text": root_token.text if root_token else None
        }
        actions.append(action_data)
        
        for t in action_tokens:
            processed_tokens.add(f"t_{t.id}")

    def _is_action_token(self, token):
        """Определяет, является ли токен действием"""
        # Любой глагол (VERB), вспомогательный глагол (AUX), или is_gerund считаем action-токеном
        if token.pos in ['VERB', 'AUX']:
            return True
        if getattr(token, 'is_gerund', False):
            return True
        feats = token.feats
        # Пример для pymorphy2/UD:
        if 'GRND' in feats.get('VerbForm', ''):
            return True  # деепричастие
        if token.pos == 'PARTCP' or feats.get('VerbForm') == 'Part':
            return True  # причастие
        
        # Проверяем модальные слова с tense (например, "можно", "нужно")
        if token.pos == 'ADV' and 'pymorphy_features' in token.feats:
            pymorphy_feats = token.feats['pymorphy_features']
            if 'tense' in pymorphy_feats:
                return True  # модальное слово с временем
        
        return False

    def _collect_entity_group(self, root_token, dependents, combined_tokens, processed_tokens=None):
        """Собирает группу токенов для сущности"""
        if processed_tokens is None:
            processed_tokens = set()
        if f"t_{root_token.id}" in processed_tokens:
            return []
        processed_tokens.add(f"t_{root_token.id}")
        group_tokens = [root_token]
        children = dependents.get(root_token.id, [])
        for child in children:
            # Исключаем другие action-токены, союзы
            if self._is_action_token(child):
                continue
            if child.pos in ['CCONJ', 'SCONJ']:
                continue
            # Включаем знаки препинания в группы (но не рекурсивно)
            if child.pos == 'PUNCT':
                if f"t_{child.id}" not in processed_tokens:
                    processed_tokens.add(f"t_{child.id}")
                    group_tokens.append(child)
                continue
            if f"t_{child.id}" not in processed_tokens:
                group_tokens.extend(self._collect_entity_group(child, dependents, combined_tokens, processed_tokens))
        return group_tokens

    def _handle_colon_in_entity(self, group_tokens, root_token, entities, processed_tokens, entity_id_counter, dependents, combined_tokens):
        """
        Обрабатывает двоеточие в сущности.
        
        Алгоритм:
        1. Находит двоеточие в группе токенов и обрезает список до двоеточия
        2. Начиная с токена двоеточия, прослеживает цепочку синтаксических зависимостей
        3. Ищет первый токен B, который имеет ссылку на корневой токен A
        4. Создает новую сущность с токеном B как корневым, используя остаток после двоеточия
        """
        logger.debug(f"Обработка двоеточия в сущности с корневым токеном '{root_token.text}' (ID: {root_token.id})")
        
        # Находим двоеточие в группе токенов
        colon_index = None
        colon_token = None
        for i, t in enumerate(group_tokens):
            if t.pos == 'PUNCT' and t.text == ':':
                colon_index = i
                colon_token = t
                break
        
        if colon_token is None:
            logger.warning("Двоеточие не найдено в группе токенов")
            return
        
        # Обрезаем группу токенов до двоеточия (исключая само двоеточие)
        tokens_before_colon = group_tokens[:colon_index]
        
        # Получаем остаток после двоеточия (исключая само двоеточие)
        tokens_after_colon = group_tokens[colon_index + 1:]
        
        # Ищем токен B, который имеет цепочку зависимостей до корневого токена A, начиная с двоеточия
        token_b = self._find_token_with_dependency_to_root(colon_token, root_token, dependents, set(), combined_tokens)
        
        if token_b:
            logger.debug(f"Найден токен B: '{token_b.text}' (ID: {token_b.id}) с зависимостью от корневого токена A")
            
            # Создаем новую сущность с токеном B как корневым, используя остаток
            tokens_after_colon.sort(key=lambda t: t.id)
            entity_text = ' '.join(t.text for t in tokens_after_colon)
            normalized_text = self._normalize_entity_text(entity_text, token_b.text)
            entity_type = "Colon Separated Entity"
            self._add_entity(entities, processed_tokens, tokens_after_colon, entity_id_counter, entity_text, normalized_text, entity_type, token_b)
        else:
            logger.debug(f"Не найден токен B с зависимостью от корневого токена A для двоеточия '{colon_token.text}'")
            if (len(tokens_before_colon) > 0):
                # возвращаем всю исходную группу
                return tokens_before_colon + [colon_token] + tokens_after_colon
            else:
                # возвращаем всю исходную группу без двоеточия
                return tokens_after_colon
        
        # Возвращаем токены до двоеточия для изменения исходной группы
        return tokens_before_colon
    
    def _is_valid_entity_root_token(self, token, combined_tokens):
        """
        Определяет, может ли токен быть корневым токеном сущности.
        
        Корнем сущности является токен, который:
        1. Указывает своим head на действие (глагол, причастие, деепричастие или токен с признаком is_action)
        2. ИЛИ имеет dep = ROOT
        
        Знаки пунктуации не могут быть корневыми токенами.
        """
        # Знаки пунктуации не могут быть корневыми токенами
        if token.pos == 'PUNCT':
            return False
        
        # Токены с dep = ROOT могут быть корневыми
        if token.rel == 'ROOT':
            return True
            
        # Токены, указывающие на действие (глагол, причастие, деепричастие)
        head_token = None
        for t in combined_tokens:
            if t.id == token.head_id:
                head_token = t
                break
                
        if head_token:
            # Проверяем, указывает ли токен на действие
            if (head_token.pos in ['VERB', 'AUX'] or 
                head_token.rel in ['acl', 'advcl'] or  # причастие, деепричастие
                getattr(head_token, 'is_action', False)):
                return True
        
        return False

    def _find_token_with_dependency_to_root(self, token, root_token, dependents, visited, combined_tokens):
        """
        Ищет токен с цепочкой зависимостей до корневого токена, начиная с заданного токена.
        
        Returns:
            Найденный токен B или None, если цепочка не найдена
        """
        if token.id in visited:
            return None  # Предотвращаем циклы
        
        visited.add(token.id)
        
        # Если текущий токен напрямую зависит от корневого токена
        if token.head_id == root_token.id:
            # Проверяем, может ли этот токен быть корневым токеном сущности
            if self._is_valid_entity_root_token(token, combined_tokens):
                return token  # Возвращаем найденный токен B
            # Если токен не подходит, продолжаем поиск дальше по цепочке
        
        # Находим токен-голову среди всех токенов предложения
        head_token = None
        for t in combined_tokens:
            if t.id == token.head_id:
                head_token = t
                break
        
        if head_token:
            result = self._find_token_with_dependency_to_root(head_token, root_token, dependents, visited, combined_tokens)
            # Если нашли подходящий токен дальше по цепочке, возвращаем его
            if result and self._is_valid_entity_root_token(result, combined_tokens):
                return result
        
        return None

    def _add_entity(self, entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type, root_token=None):
        """Добавляет сущность в список"""
        entity_id = f"e_{entity_id_counter}"
        entity_data = {
            "entity_id": entity_id,
            "id": entity_id,  # Оставляем для совместимости
            "text": entity_text,
            "normalized_text": normalized_text,
            "type": entity_type,
            "token_ids": [f"t_{t.id}" for t in group_tokens],
            "root_token_id": f"t_{root_token.id}" if root_token else None,
            "root_token_text": root_token.text if root_token else None
        }
        entities.append(entity_data)
        for t in group_tokens:
            processed_tokens.add(f"t_{t.id}")

    def _try_build_adv_group(self, token, tokens_by_id, processed_tokens):
        """Пытается построить группу наречий"""
        if token.pos == 'ADV':
            head = tokens_by_id.get(token.head_id)
            if not (head and head.pos == 'VERB'):
                group_tokens = [token]
                entity_type = "Adverb"
                return (group_tokens, entity_type, token.text)
        return None

    def _normalize_entity_text(self, text: str, main_word: str = None) -> str:
        """Нормализация текста сущности с помощью pyphrasy"""
        if self.phrase_analyzer:
            normalized = self.phrase_analyzer.normalize_entity(text, main_word)
            return normalized
        return text

    def _merge_duplicate_entities(self, entities: List[Dict]) -> List[Dict]:
        """Объединение дублирующихся сущностей"""
        if not entities:
            return entities
        
        normalized_groups = {}
        for entity in entities:
            normalized_text = entity.get('normalized_text', entity['text'])
            if normalized_text not in normalized_groups:
                normalized_groups[normalized_text] = []
            normalized_groups[normalized_text].append(entity)
        
        merged_entities = []
        
        for normalized_text, group in normalized_groups.items():
            if len(group) == 1:
                merged_entities.append(group[0])
            else:
                longest_entity = max(group, key=lambda x: len(x['text'].split()))
                merged_entities.append(longest_entity)
        
        return merged_entities

    def _load_previous_stages_from_cache(self, state: FragmentProcessingState):
        """Загрузить результаты предыдущих этапов из кэша"""
        super()._load_previous_stages_from_cache(state)

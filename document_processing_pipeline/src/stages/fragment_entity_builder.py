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
            logger.info(f"Пропускаем entity_builder для фрагмента {state.fragment_id}")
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
            # Проверяем наличие необходимых данных
            if not state.linguistic_analysis or not state.linguistic_analysis.tokens:
                self._handle_error(state, Exception("Отсутствуют результаты лингвистического анализа"))
                return state
            
            # Строим сущности из токенов
            entities_result = self._build_entities_from_tokens(
                state.linguistic_analysis.tokens, 
                state.linguistic_analysis.sentences
            )
            
            # Создаем результат
            result = EntityBuilderResult(
                entities=entities_result['entities'],
                entity_count=entities_result['entity_count'],
                processed_tokens=entities_result['processed_tokens'],
                entity_types=entities_result.get('entity_types', {})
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
    
    def _build_entities_from_tokens(self, tokens: List[Dict], sentences: List[Dict]) -> Dict:
        """Строит сущности из готовых токенов"""
        logger.info("=== Сборка сущностей ===")
        
        # Извлекаем сущности из готовых токенов
        entities_result = self._extract_entities_from_tokens(tokens, sentences)
        
        logger.info(f"Сборка сущностей завершена. Создано сущностей: {len(entities_result['entities'])}")
        
        return {
            'entities': entities_result['entities'],
            'entity_count': len(entities_result['entities']),
            'processed_tokens': list(entities_result['processed_tokens']),
            'entity_types': entities_result.get('entity_types', {})
        }
    
    def _extract_entities_from_tokens(self, tokens: List[Dict], sentences: List[Dict]) -> Dict:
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
                for doc_token in tokens:
                    # Получаем global_id токена
                    doc_token_global_id = int(doc_token.get('global_id', '1').split('_')[1]) if isinstance(doc_token.get('global_id', '1'), str) and '_' in doc_token.get('global_id', '1') else int(doc_token.get('global_id', '1'))
                    
                    # Проверяем, соответствует ли этот токен индексу SpaCy
                    # Для этого нужно найти позицию токена в общем списке
                    token_position = None
                    for i, t in enumerate(tokens):
                        t_global_id = int(t.get('global_id', '1').split('_')[1]) if isinstance(t.get('global_id', '1'), str) and '_' in t.get('global_id', '1') else int(t.get('global_id', '1'))
                        if t_global_id == doc_token_global_id:
                            token_position = i
                            break
                    
                    if token_position == spacy_head_idx:
                        head_global_id = doc_token_global_id
                        head_token = doc_token
                        break
                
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
        
        
        entities = self._merge_duplicate_entities(entities)
        
        # Подсчитываем типы сущностей
        entity_types = {}
        for entity in entities:
            entity_type = entity.get('type', 'Unknown')
            entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
        
        return {
            'entities': entities,
            'entity_count': len(entities),
            'processed_tokens': list(processed_tokens),
            'entity_types': entity_types
        }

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
        
        # Получаем остаток после двоеточия (включая само двоеточие)
        tokens_after_colon = group_tokens[colon_index:]
        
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
        
        # Возвращаем токены до двоеточия для изменения исходной группы
        return tokens_before_colon
    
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
            return token  # Возвращаем найденный токен B
        
        # Находим токен-голову среди всех токенов предложения
        head_token = None
        for t in combined_tokens:
            if t.id == token.head_id:
                head_token = t
                break
        
        if head_token:
            return self._find_token_with_dependency_to_root(head_token, root_token, dependents, visited, combined_tokens)
        
        return None

    def _add_entity(self, entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type, root_token=None):
        """Добавляет сущность в список"""
        entity_data = {
            "id": f"e_{entity_id_counter}",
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
        try:
            # Загружаем лингвистический анализ из кэша
            linguistic_cache_key = f"linguistic_analysis:{state.document_id}:{state.global_fragment_number}"
            cached_linguistic = self._load_from_cache(state, linguistic_cache_key, ignore_force_restart=True)
            if cached_linguistic:
                from fragment_models.fragment_processing_stages import LinguisticAnalysisResult
                state.linguistic_analysis = LinguisticAnalysisResult(**cached_linguistic)
                logger.info("Лингвистический анализ загружен из кэша")
            else:
                logger.warning("Лингвистический анализ не найден в кэше")
                
        except Exception as e:
            logger.warning(f"Ошибка загрузки предыдущих этапов из кэша: {e}")

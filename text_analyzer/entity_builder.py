from typing import Dict, List, Set
from src.utils.logger import setup_logger
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODALITY_CONFIG, ACTION_DETECTION_CONFIG
from razdel import sentenize, tokenize
from types import SimpleNamespace
import re
from src.text_analyzer.model_manager import ModelManager


class EntityBuilder:
    """Класс для сборки сущностей из токенов с использованием старой логики создания фраз"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация сборщика сущностей"""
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
        from src.text_analyzer.phrase_analyzer import PhraseAnalyzer
        self.phrase_analyzer = PhraseAnalyzer(data_path)
        

    
    def build_entities(self, tokens: Dict, sentences: Dict) -> Dict:
        """
        Строит сущности из готовых токенов
        
        Args:
            tokens: Словарь токенов с морфологической и синтаксической информацией
            sentences: Словарь предложений с token_ids
            
        Returns:
            Dict с созданными сущностями
        """
        self.logger.info("=== Сборка сущностей ===")
        
        # Извлекаем сущности из готовых токенов
        entities_result = self._extract_entities_from_tokens(tokens, sentences)
        
        self.logger.info(f"Сборка сущностей завершена. Создано сущностей: {len(entities_result['entities'])}")
        
        return {
            'entities': entities_result['entities'],
            'entity_count': len(entities_result['entities']),
            'processed_tokens': list(entities_result['processed_tokens'])
        }
    
    def _extract_entities_from_tokens(self, tokens: Dict, sentences: Dict) -> Dict:
        """Извлекает сущности из готовых токенов (адаптация под логику entities.py)"""
        entities = []
        entity_id_counter = 1
        processed_tokens = set()
        
        for sentence_id in sorted(sentences.keys()):
            sentence = sentences[sentence_id]
            sentence_tokens = [tokens[token_id] for token_id in sentence['token_ids']]
            sentence_token_objs = []
            for token in sentence_tokens:
                token_obj = SimpleNamespace()
                token_obj.id = int(token['id'].split('_')[1]) if isinstance(token['id'], str) and '_' in token['id'] else int(token['id'])
                token_obj.text = token['text']
                token_obj.pos = token['morph']['pos']
                token_obj.rel = token['syntax']['relation']
                token_obj.head_id = int(token['syntax']['head_id']) if isinstance(token['syntax']['head_id'], str) else token['syntax']['head_id']
                token_obj.feats = {}
                if 'slovnet_features' in token['morph']:
                    token_obj.feats.update(token['morph']['slovnet_features'])
                if 'pymorphy_features' in token['morph']:
                    token_obj.feats.update(token['morph']['pymorphy_features'])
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
                    group_tokens = self.collect_entity_group(token, dependents, sentence_token_objs, processed_tokens)
                    if group_tokens:
                        group_tokens.sort(key=lambda t: t.id)
                        entity_text = ' '.join(t.text for t in group_tokens)
                        normalized_text = self._normalize_entity_text(entity_text, token.text)
                        entity_type = "Noun Group"
                        self._add_entity(entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type)
                        entity_id_counter += 1
                        continue
            
            # --- Затем обрабатываем действия ---
            for token in sentence_token_objs:
                if f"t_{token.id}" in processed_tokens:
                    continue
                if self._is_action_token(token) and token.pos not in ['VERB', 'AUX']:
                    group_tokens = self.collect_entity_group(token, dependents, sentence_token_objs, processed_tokens)
                    if group_tokens:
                        group_tokens.sort(key=lambda t: t.id)
                        entity_text = ' '.join(t.text for t in group_tokens)
                        normalized_text = self._normalize_entity_text(entity_text, token.text)
                        entity_type = 'action'
                        self._add_entity(entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type)
                        entity_id_counter += 1
                        continue
            
            # --- Наконец обрабатываем числовые токены как отдельные сущности ---
            for token in sentence_token_objs:
                if f"t_{token.id}" in processed_tokens:
                    continue
                if token.pos == 'NUM':
                    group_tokens = self.collect_entity_group(token, dependents, sentence_token_objs, processed_tokens)
                    if group_tokens:
                        group_tokens.sort(key=lambda t: t.id)
                        entity_text = ' '.join(t.text for t in group_tokens)
                        normalized_text = self._normalize_entity_text(entity_text, token.text)
                        entity_type = "Numeric Group"
                        self._add_entity(entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type)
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
                    self._add_entity(entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type)
                    entity_id_counter += 1
        entities = self._merge_duplicate_entities(entities)
        return {
            'entities': entities,
            'entity_count': len(entities),
            'processed_tokens': list(processed_tokens)
        }

    def _is_action_token(self, token):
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
        
        # Можно добавить другие условия для герундиев
        return False

    def collect_entity_group(self, root_token, dependents, combined_tokens, processed_tokens=None):
        if processed_tokens is None:
            processed_tokens = set()
        if f"t_{root_token.id}" in processed_tokens:
            return []
        processed_tokens.add(f"t_{root_token.id}")
        group_tokens = [root_token]
        children = dependents.get(root_token.id, [])
        for child in children:
            # Исключаем другие action-токены, пунктуацию, союзы
            if self._is_action_token(child):
                continue
            if child.pos in ['PUNCT', 'CCONJ', 'SCONJ']:
                continue
            if f"t_{child.id}" not in processed_tokens:
                group_tokens.extend(self.collect_entity_group(child, dependents, combined_tokens, processed_tokens))
        return group_tokens

    def _add_entity(self, entities, processed_tokens, group_tokens, entity_id_counter, entity_text, normalized_text, entity_type):
        entity_data = {
            "id": f"e_{entity_id_counter}",
            "text": entity_text,
            "normalized_text": normalized_text,
            "type": entity_type,
            "token_ids": [f"t_{t.id}" for t in group_tokens]
        }
        entities.append(entity_data)
        for t in group_tokens:
            processed_tokens.add(f"t_{t.id}")

    def _try_build_noun_or_circum_group(self, token, tokens_by_id, dependents):
        head = tokens_by_id.get(token.head_id)
        if head and head.pos in ['NOUN', 'PROPN', 'NUM'] and token.rel not in ['root', 'conj']:
            return None
        if token.rel in ['advmod', 'obl']:
            head = tokens_by_id.get(token.head_id)
            if head and head.pos == 'VERB':
                group_tokens = [token]
                def collect_all_dependents(root_token, collected_tokens):
                    children = dependents.get(root_token.id, [])
                    for child in children:
                        if f"t_{child.id}" not in [f"t_{t.id}" for t in collected_tokens]:
                            collected_tokens.append(child)
                            collect_all_dependents(child, collected_tokens)
                collect_all_dependents(token, group_tokens)
                return (group_tokens, "Circumstantial Group", token.text)
        return None

    def _try_build_noun_group(self, token, dependents, sentence_token_objs, processed_tokens):
        phrase_tokens, _ = self.collect_and_normalize_phrase_tokens(token, dependents, sentence_token_objs, processed_tokens)
        if phrase_tokens:
            is_numeric = any(t.pos == 'NUM' for t in phrase_tokens)
            entity_type = "Numeric Group" if is_numeric else "Noun Group"
            return (phrase_tokens, entity_type, token.text)
        return None

    def _try_build_appos_group(self, token, dependents, processed_tokens):
        children = dependents.get(token.id, [])
        appos_group = [token]
        for child in children:
            if child.rel == 'appos' and child.pos in ['NOUN', 'PROPN'] and f"t_{child.id}" not in processed_tokens:
                appos_group.append(child)
        if len(appos_group) > 1:
            return (appos_group, "Noun Group", token.text)
        return None

    def _try_build_mod_group(self, token, dependents, sentence_token_objs, processed_tokens):
        phrase_tokens, _ = self.collect_and_normalize_phrase_tokens(token, dependents, sentence_token_objs, processed_tokens)
        if phrase_tokens:
            is_numeric = any(t.pos == 'NUM' for t in phrase_tokens)
            entity_type = "Numeric Group" if is_numeric else "Noun Group"
            return (phrase_tokens, entity_type, token.text)
        return None

    def _try_build_adv_group(self, token, tokens_by_id, processed_tokens):
        if token.pos == 'ADV':
            head = tokens_by_id.get(token.head_id)
            if not (head and head.pos == 'VERB'):
                group_tokens = [token]
                entity_type = "Adverb"
                return (group_tokens, entity_type, token.text)
        return None


        
    def _normalize_entity_text(self, text: str, main_word: str = None) -> str:
        """Нормализация текста сущности с помощью pyphrasy"""
        normalized = self.phrase_analyzer.normalize_entity(text, main_word)
        return normalized
    

    
    def _is_action_by_suffix(self, entity_text: str) -> bool:
        """Определяет, является ли сущность действием по суффиксам"""
        action_suffixes = ACTION_DETECTION_CONFIG["action_suffixes"]
        action_terms = ACTION_DETECTION_CONFIG["action_terms"]
        if entity_text.lower() in action_terms:
            return True
        for suffix in action_suffixes:
            if entity_text.lower().endswith(suffix):
                return True
        return False
    
    def _get_lemma(self, token_text: str) -> str:
        """Получает лемму токена с кэшированием"""
        if token_text in self.lemma_cache:
            return self.lemma_cache[token_text]
        
        parsed = self.pymorphy.parse(token_text)
        if parsed:
            lemma = parsed[0].normal_form
            self.lemma_cache[token_text] = lemma
            return lemma
        return token_text
    
    def _get_short_masc_sing_form(self, word: str) -> str:
        """Приводит краткое прилагательное к мужскому роду единственного числа"""
        parsed = self.pymorphy.parse(word)
        for variant in parsed:
            if 'ADJS' in variant.tag:
                inflected = variant.inflect({'masc', 'sing'})
                if inflected:
                    return inflected.word
        return word.lower()
    
    def _get_all_modal_words(self) -> set:
        """Возвращает объединение всех модальных слов из конфигурации"""
        all_modal_words = set()
        for modality_type in ['obligation', 'possibility', 'desire', 'readiness']:
            if modality_type in MODALITY_CONFIG:
                all_modal_words.update(MODALITY_CONFIG[modality_type])
        
        if 'modal_adjectives' in MODALITY_CONFIG:
            all_modal_words.update(MODALITY_CONFIG['modal_adjectives'])
        
        return all_modal_words
    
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
    

    
    def _normalize_action_text(self, text: str) -> str:
        """Нормализация текста действия с помощью pyphrasy"""
        normalized = self.phrase_analyzer.normalize_action(text)
        if normalized != text:
            pass
        return normalized
    
    def _extract_aux_features(self, action_token, combined_tokens) -> Dict:
        """Извлекает признаки вспомогательных глаголов (aux)"""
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
        """Проверяет, является ли слово модальным прилагательным"""
        modal_adjectives = MODALITY_CONFIG.get('modal_adjectives', set())
        normalized_word = self._get_short_masc_sing_form(word)
        return normalized_word in modal_adjectives

    def collect_and_normalize_phrase_tokens(self, root_token, dependents, combined_tokens, processed_tokens=None):
        """Собирает токены фразы и нормализует их"""
        if processed_tokens is None:
            processed_tokens = set()
        
        # Сначала собираем токены фразы
        phrase_tokens = self.collect_phrase_tokens(root_token, dependents, combined_tokens, processed_tokens)
        
        # Проверяем на модальность
        children = dependents.get(root_token.head_id, [])
        modal_words = self._get_all_modal_words()
        has_modal_verb = False
        for child in children:
            child_lemma = self._get_lemma(child.text)
            if child.rel == 'aux' or (child.pos == 'VERB' and (child.text in modal_words or child_lemma in modal_words)):
                has_modal_verb = True
                break
        
        has_modal_adjective = False
        for child in children:
            if child.pos == 'ADJ':
                child_lemma = self._get_lemma(child.text)
                normalized_child = self._get_short_masc_sing_form(child.text)
                if (child.text in modal_words or child_lemma in modal_words or normalized_child in modal_words):
                    has_modal_adjective = True
                    break
        
        # Если есть модальный глагол или модальное прилагательное, не создаем сущность
        if has_modal_verb or has_modal_adjective:
            return [], ""
        
        if not phrase_tokens:
            return [], ""
        
        # Нормализация токенов
        proper_noun_flags = [t.pos == 'PROPN' for t in phrase_tokens]
        normalized_tokens = []
        main_word_normalized = root_token.text
        main_gender = root_token.feats.get('Gender')
        main_number = root_token.feats.get('Number')
        
        parsed = self.pymorphy.parse(root_token.text)
        if parsed:
            for parse in parsed:
                if 'NOUN' in parse.tag:
                    normalized = parse.inflect({'nomn', 'sing'})
                    if normalized:
                        if root_token.pos == 'PROPN':
                            if root_token.text[0].isupper():
                                main_word_normalized = normalized.word[0].upper() + normalized.word[1:]
                            else:
                                main_word_normalized = normalized.word
                        else:
                            main_word_normalized = normalized.word
                        normalized_parsed = self.pymorphy.parse(main_word_normalized)
                        if normalized_parsed:
                            for norm_parse in normalized_parsed:
                                if 'NOUN' in norm_parse.tag:
                                    main_gender = norm_parse.tag.gender
                                    main_number = norm_parse.tag.number
                                    break
                        break
        
        phrase_tokens.sort(key=lambda t: int(t.id))
        for i, token in enumerate(phrase_tokens):
            if token.id == root_token.id:
                if proper_noun_flags[i]:
                    normalized_tokens.append(main_word_normalized)
                else:
                    normalized_tokens.append(main_word_normalized.lower())
            elif token.rel == 'case':
                if token.head_id == root_token.id:
                    continue
                else:
                    normalized_tokens.append(token.text)
            elif token.rel in ['amod', 'det']:
                if token.head_id == root_token.id and main_gender and main_number:
                    parsed = self.pymorphy.parse(token.text)
                    if parsed:
                        for parse in parsed:
                            if any(pos in parse.tag for pos in ['ADJF', 'ADJS', 'NPRO']):
                                inflect_grammemes = {'nomn', main_number}
                                if main_gender:
                                    inflect_grammemes.add(main_gender)
                                normalized = parse.inflect(inflect_grammemes)
                                if normalized:
                                    normalized_tokens.append(normalized.word)
                                    break
                        else:
                            normalized_tokens.append(token.text)
                    else:
                        normalized_tokens.append(token.text)
                else:
                    normalized_tokens.append(token.text)
            else:
                normalized_tokens.append(token.text)
        
        return phrase_tokens, ' '.join(normalized_tokens)
    
    def collect_phrase_tokens(self, root_token, dependents, combined_tokens, processed_tokens=None):
        if processed_tokens is None:
            processed_tokens = set()
        if f"t_{root_token.id}" in processed_tokens:
            return []
        processed_tokens.add(f"t_{root_token.id}")
        phrase_tokens = [root_token]

        def recursive_collect(token):
            children = dependents.get(token.id, [])
            for child in children:
                if f"t_{child.id}" in [f"t_{t.id}" for t in phrase_tokens]:
                    continue
                # Рекурсивно собираем для существительных
                if child.pos in ['NOUN', 'PROPN', 'NUM']:
                    child_phrase = self.collect_phrase_tokens(child, dependents, combined_tokens, processed_tokens)
                    for child_token in child_phrase:
                        if f"t_{child_token.id}" not in [f"t_{t.id}" for t in phrase_tokens]:
                            phrase_tokens.append(child_token)
                # Для модификаторов (amod, det, nummod, case и др.) и наречий
                elif child.rel in ['amod', 'det', 'nummod', 'case', 'appos', 'acl'] or child.pos == 'ADV':
                    phrase_tokens.append(child)
                    recursive_collect(child)
        recursive_collect(root_token)
        # phrase_tokens.sort(key=lambda t: int(t.id))  # сортировка убрана, делается снаружи
        return phrase_tokens


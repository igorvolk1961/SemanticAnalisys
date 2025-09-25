from typing import Dict, List, Set
from src.utils.logger import setup_logger
from types import SimpleNamespace
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODALITY_CONFIG, ACTION_DETECTION_CONFIG
from src.text_analyzer.model_manager import ModelManager


class ActionBuilder:
    """Класс для сборки действий из токенов"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация сборщика действий"""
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
    
    def build_actions(self, tokens: Dict, sentences: Dict, processed_tokens: Set[str] = None) -> Dict:
        """
        Строит действия из токенов
        
        Args:
            tokens: Словарь токенов
            sentences: Словарь предложений
            processed_tokens: Множество ID токенов, уже обработанных при сборке сущностей
            
        Returns:
            Dict с созданными действиями
        """
        self.logger.info("=== Сборка действий ===")
        
        actions = []
        action_id_counter = 1
        
        # Группируем токены по предложениям
        for sentence_id, sentence_data in sentences.items():
            sentence_tokens = [tokens[token_id] for token_id in sentence_data['token_ids']]
            
            # Строим действия для каждого предложения
            sentence_actions = self._build_actions_for_sentence(sentence_tokens, action_id_counter, processed_tokens)
            
            # Обновляем счетчик
            action_id_counter += len(sentence_actions)
            
            # Добавляем действия в общий список
            actions.extend(sentence_actions)
        
        self.logger.info(f"Сборка действий завершена. Создано действий: {len(actions)}")
        
        return {
            'actions': actions,
            'action_count': len(actions)
        }
    
    def _build_actions_for_sentence(self, sentence_tokens: List[Dict], start_action_id: int, processed_tokens: Set[str] = None) -> List[Dict]:
        """
        Строит действия для одного предложения (адаптация под логику entities.py)
        """
        actions = []
        action_id_counter = start_action_id
        if processed_tokens is None:
            processed_tokens = set()
        else:
            # Преобразуем строковые ID в числовые для совместимости
            processed_tokens = {int(token_id.split('_')[1]) if isinstance(token_id, str) and '_' in token_id else int(token_id) 
                              for token_id in processed_tokens}
        # Преобразуем токены в SimpleNamespace с числовыми id
        combined_tokens = []
        for token in sentence_tokens:
            token_obj = SimpleNamespace()
            token_obj.id = int(token['id'].split('_')[1]) if isinstance(token['id'], str) and '_' in token['id'] else int(token['id'])
            token_obj.text = token['text']
            token_obj.pos = token['morph']['pos']
            token_obj.rel = token['syntax']['relation']
            token_obj.head_id = int(token['syntax']['head_id']) if isinstance(token['syntax']['head_id'], str) else token['syntax']['head_id']
            # Объединяем slovnet_features и pymorphy_features
            token_obj.feats = {}
            if 'slovnet_features' in token['morph']:
                token_obj.feats.update(token['morph']['slovnet_features'])
            if 'pymorphy_features' in token['morph']:
                token_obj.feats.update(token['morph']['pymorphy_features'])
            combined_tokens.append(token_obj)
        tokens_by_id = {t.id: t for t in combined_tokens}
        
        # Создаем маппинг локальных ID на глобальные ID для head_id
        local_to_global_mapping = {}
        for i, t in enumerate(combined_tokens):
            local_to_global_mapping[i + 1] = t.id  # Slovnet использует 1-based индексы
        
        # Преобразуем head_id из локальных в глобальные
        for t in combined_tokens:
            if t.head_id in local_to_global_mapping:
                t.head_id = local_to_global_mapping[t.head_id]
            elif t.head_id == 0:  # ROOT
                t.head_id = 0
        
        dependents = {}
        for t in combined_tokens:
            if t.head_id not in dependents:
                dependents[t.head_id] = []
            dependents[t.head_id].append(t)
        # --- Имённые сказуемые (root=ADJ + nsubj=NOUN) ---
        for token in combined_tokens:
            if f"t_{token.id}" in processed_tokens:
                continue
            if token.pos == 'ADJ' and token.rel == 'root':
                children = dependents.get(token.id, [])
                nsubj = None
                for child in children:
                    if child.rel == 'nsubj' and child.pos in ['NOUN', 'PROPN']:
                        if child.id in processed_tokens:
                            continue
                        nsubj = child
                        break
                # Собираем все модификаторы (например, наречия, вводные слова)
                action_tokens = [token]  # Начинаем с самого прилагательного
                if nsubj:
                    action_tokens.insert(0, nsubj)  # Добавляем подлежащее в начало, если есть
                for child in children:
                    if child.rel in ['advmod', 'obl', 'discourse', 'expl', 'aux', 'cop'] and f"t_{child.id}" not in [f"t_{t.id}" for t in action_tokens]:
                        action_tokens.append(child)
                action_tokens.sort(key=lambda t: t.id)
                action_text = ' '.join(t.text for t in action_tokens)
                action_data = {
                    'id': f'a_{action_id_counter}',
                    'text': action_text,
                    'normalized_text': action_text,
                    'pos': 'ADJ',
                    'morph_features': dict(token.feats),
                    'token_ids': [f't_{t.id}' for t in action_tokens],
                    'type': 'nominal_predicate'
                }
                actions.append(action_data)
                action_id_counter += 1
                for t in action_tokens:
                    processed_tokens.add(f"t_{t.id}")
                continue
        # --- Для каждого глагола и модального слова собираем глагольную фразу ---
        for token in combined_tokens:
            if f"t_{token.id}" in processed_tokens:
                continue
            if token.pos in ['VERB', 'AUX', 'ADV']:
                # ADV — для модальных слов типа "можно"
                action_tokens = self._collect_action_phrase_tokens(token, dependents, combined_tokens, processed_tokens)
                for t in action_tokens:
                    processed_tokens.add(f"t_{t.id}")
                action_text = ' '.join(t.text for t in action_tokens)
                action_data = {
                    'id': f'a_{action_id_counter}',
                    'text': action_text,
                    'normalized_text': action_text,
                    'pos': token.pos,
                    'morph_features': dict(token.feats),
                    'token_ids': [f't_{t.id}' for t in action_tokens]
                }
                actions.append(action_data)
                action_id_counter += 1
        return actions

    def _collect_action_phrase_tokens(self, root_token, dependents, combined_tokens, processed_tokens=None):
        if processed_tokens is None:
            processed_tokens = set()
        else:
            processed_tokens = {f"t_{token_id.split('_')[1]}" if isinstance(token_id, str) and '_' in token_id else f"t_{token_id}" for token_id in processed_tokens}
        action_tokens = [root_token]
        children = dependents.get(root_token.id, [])
        for child in children:
            # Включаем все содержательные зависимые токены, кроме союзов и пунктуации
            if child.pos not in ['CCONJ', 'SCONJ', 'CONJ', 'PUNCT'] and f"t_{child.id}" not in [f"t_{t.id}" for t in action_tokens] and f"t_{child.id}" not in processed_tokens:
                action_tokens.append(child)
                # Рекурсивно добавляем зависимых
                subchildren = dependents.get(child.id, [])
                for subchild in subchildren:
                    if subchild.pos not in ['CCONJ', 'SCONJ', 'CONJ', 'PUNCT'] and f"t_{subchild.id}" not in [f"t_{t.id}" for t in action_tokens] and f"t_{subchild.id}" not in processed_tokens:
                        action_tokens.append(subchild)
        action_tokens.sort(key=lambda t: t.id)
        return action_tokens
    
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
    
    def _get_all_modal_words(self) -> set:
        """Возвращает объединение всех модальных слов из конфигурации"""
        all_modal_words = set()
        for modality_type in ['obligation', 'possibility', 'desire', 'readiness']:
            if modality_type in MODALITY_CONFIG:
                all_modal_words.update(MODALITY_CONFIG[modality_type])
        
        if 'modal_adjectives' in MODALITY_CONFIG:
            all_modal_words.update(MODALITY_CONFIG['modal_adjectives'])
        
        return all_modal_words 
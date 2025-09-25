from typing import List, Dict, Optional, Tuple
import pymorphy2
import re
import json
from types import SimpleNamespace
from razdel import sentenize, tokenize
from slovnet import Syntax, Morph
from navec import Navec
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG, MODALITY_CONFIG
from .relations_base import BaseRelationsAnalyzer
from src.utils.logger import setup_logger
from src.text_analyzer.model_manager import ModelManager

class ActionParticipantsAnalyzer(BaseRelationsAnalyzer):
    """Анализатор участников действий"""
    
    def __init__(self, data_path: str = 'data/', llama_server_url: Optional[str] = None):
        """Инициализация анализатора участников действий"""
        super().__init__(data_path, llama_server_url)
        
        self.model_manager = ModelManager()
        
        # Инициализация pymorphy для лемматизации
        # Используем общий экземпляр из ModelManager
        self.morph_analyzer = self.model_manager.get_morphological_analyzer(data_path)
        self.pymorphy = self.morph_analyzer.pymorph
        
        # Кэш для лемм, чтобы избежать повторных вызовов pymorphy
        self.lemma_cache = {}
        
        # Определение ролей для алгоритмического анализа
        self.algorithmic_roles = {'subject', 'patient', 'object'}
        
        # Определение ролей для LLM анализа
        self.llm_roles = {
            'instrument', 'location', 'time', 'purpose', 'cause', 
            'condition', 'start_condition', 'stop_condition', 
            'direction', 'focus', 'other'
        }
    
    def analyze_participants(self, text: str, entities: List[Dict], actions: List[Dict], syntax_data: Dict = None) -> List[Dict]:
        """
        Анализ участников действий (action/participants) с указанием роли
        Комбинированный подход: алгоритмические методы + LLM
        
        Args:
            text: Обработанный текст
            entities: Список сущностей
            actions: Список действий
            syntax_data: Синтаксические данные (опционально)
            
        Returns:
            Список отношений участников действий
        """
        self.logger.info("Анализируем участников действий...")
        
        relations = []
        
        # Проверяем, что текст не пустой
        if not text or not text.strip():
            return relations
        
        # Шаг 1: Алгоритмический анализ базовых ролей (subject, patient, object)
        algorithmic_relations = self._analyze_algorithmic_participants(text, entities, actions, syntax_data)
        relations.extend(algorithmic_relations)
        
        # Шаг 2: LLM анализ сложных ролей
        # if self.llm_client:
        #     llm_relations = self._analyze_llm_participants(text, entities, actions, algorithmic_relations)
        #     relations.extend(llm_relations)
        
        return relations
    
    def _analyze_algorithmic_participants(self, text: str, entities: List[Dict], actions: List[Dict], syntax_data: Dict = None) -> List[Dict]:
        """
        Алгоритмический анализ базовых ролей участников (subject, patient, object)
        Использует готовые синтаксические данные вместо повторного парсинга
        """
        self.logger.info("Выполняем алгоритмический анализ базовых ролей...")
        
        relations = []
        
        # Если нет синтаксических данных, возвращаем пустой список
        if not syntax_data or 'combined_tokens_by_sentence' not in syntax_data:
            self.logger.warning("Нет синтаксических данных для анализа участников")
            return relations
        
        combined_tokens_by_sentence = syntax_data['combined_tokens_by_sentence']
        
        # Создаем словарь для быстрого поиска действий по токенам
        action_token_mapping = {}
        for action in actions:
            action_words = action['text'].split()
            for word in action_words:
                if word not in action_token_mapping:
                    action_token_mapping[word] = []
                action_token_mapping[word].append(action['id'])
        
        # Создаем словарь для быстрого поиска сущностей по токенам
        entity_token_mapping = {}
        for entity in entities:
            entity_words = entity['text'].split()
            for word in entity_words:
                if word not in entity_token_mapping:
                    entity_token_mapping[word] = []
                entity_token_mapping[word].append(entity['id'])
        
        # Анализируем каждое предложение
        for sent_idx, combined_tokens in enumerate(combined_tokens_by_sentence):
            self.logger.debug(f"Анализируем предложение {sent_idx + 1}")
            
            # Создаем словарь зависимостей для текущего предложения
            dependents = {i: [] for i in range(len(combined_tokens) + 1)}
            for token in combined_tokens:
                dependents[int(token['head_id'])].append(token)
            
            # Находим действия в текущем предложении
            actions_in_sentence = set()
            for token in combined_tokens:
                if token['text'] in action_token_mapping:
                    actions_in_sentence.update(action_token_mapping[token['text']])
            
            # Анализируем каждое действие в предложении
            for action_id in actions_in_sentence:
                action = next((a for a in actions if a['id'] == action_id), None)
                if not action:
                    continue
                
                action_text = action['text']
                action_words = action_text.split()
                
                # Проверяем, что ВСЕ слова действия присутствуют в текущем предложении
                sentence_words = {token['text'] for token in combined_tokens}
                if not sentence_words.issuperset(set(action_words)):
                    continue
                
                # Находим токены действия в предложении
                action_tokens = []
                for token in combined_tokens:
                    if token['text'] in action_words:
                        action_tokens.append(token)
                
                # Проверяем, что слова действия находятся рядом (в пределах 3 токенов друг от друга)
                if len(action_tokens) > 1:
                    action_token_ids = [int(token['id']) for token in action_tokens]
                    max_distance = max(action_token_ids) - min(action_token_ids)
                    if max_distance > 3:  # Если слова слишком далеко друг от друга, пропускаем
                        continue
                
                # ДОПОЛНИТЕЛЬНАЯ ПРОВЕРКА: убеждаемся, что это именно то предложение, где должно быть действие
                # Проверяем, что все слова действия идут подряд в предложении
                sentence_words_list = [token['text'] for token in combined_tokens]
                action_words_list = action_text.split()
                
                # Ищем последовательность слов действия в предложении
                found_consecutive = False
                for i in range(len(sentence_words_list) - len(action_words_list) + 1):
                    if sentence_words_list[i:i+len(action_words_list)] == action_words_list:
                        found_consecutive = True
                        break
                
                if not found_consecutive:
                    continue
                
                # Ищем участников действия
                participants = []
                
                for action_token in action_tokens:
                    # Ищем подлежащие (nsubj и nsubj:pass)
                    for token in combined_tokens:
                        if (token['head_id'] == action_token['id'] and 
                            token['rel'] in ['nsubj', 'nsubj:pass'] and 
                            token['pos'] in ['NOUN', 'PROPN', 'PRON']):
                            
                            # Находим соответствующую сущность
                            entity_id = self._find_entity_by_token_mapping(token, entity_token_mapping, action_token['id'], combined_tokens)
                            if entity_id:
                                # Находим текст сущности для удобства чтения
                                entity_text = next((e['text'] for e in entities if e['id'] == entity_id), token['text'])
                                
                                # Определяем роль на основе типа связи
                                if token['rel'] == 'nsubj':
                                    role = 'subject'  # Активный инициатор
                                elif token['rel'] == 'nsubj:pass':
                                    role = 'patient'  # Объект действия в пассивном залоге
                                
                                participants.append({
                                    'entity_id': entity_id,
                                    'entity_text': entity_text,  # Добавляем текст для удобства чтения
                                    'role': role
                                })
                    
                    # Ищем прямые дополнения (obj) - могут быть patient или object
                    for token in combined_tokens:
                        if (token['head_id'] == action_token['id'] and 
                            token['rel'] == 'obj' and 
                            token['pos'] in ['NOUN', 'PROPN', 'PRON']):
                            
                            entity_id = self._find_entity_by_token_mapping(token, entity_token_mapping, action_token['id'], combined_tokens)
                            if entity_id:
                                # Находим текст сущности для удобства чтения
                                entity_text = next((e['text'] for e in entities if e['id'] == entity_id), token['text'])
                                
                                # Определяем роль на основе залога глагола
                                role = self._determine_object_role(action_token, token)
                                participants.append({
                                    'entity_id': entity_id,
                                    'entity_text': entity_text,  # Добавляем текст для удобства чтения
                                    'role': role
                                })
                    
                    # Ищем косвенные дополнения (iobj)
                    for token in combined_tokens:
                        if (token['head_id'] == action_token['id'] and 
                            token['rel'] == 'iobj' and 
                            token['pos'] in ['NOUN', 'PROPN', 'PRON']):
                            
                            entity_id = self._find_entity_by_token_mapping(token, entity_token_mapping, action_token['id'], combined_tokens)
                            if entity_id:
                                # Находим текст сущности для удобства чтения
                                entity_text = next((e['text'] for e in entities if e['id'] == entity_id), token['text'])
                                
                                participants.append({
                                    'entity_id': entity_id,
                                    'entity_text': entity_text,  # Добавляем текст для удобства чтения
                                    'role': 'recipient'
                                })
                    
                    # Ищем косвенные дополнения (obl) - часто агенты в пассивных конструкциях
                    for token in combined_tokens:
                        if (token['head_id'] == action_token['id'] and 
                            token['rel'] == 'obl' and 
                            token['pos'] in ['NOUN', 'PROPN', 'PRON']):
                            
                            entity_id = self._find_entity_by_token_mapping(token, entity_token_mapping, action_token['id'], combined_tokens)
                            if entity_id:
                                # Находим текст сущности для удобства чтения
                                entity_text = next((e['text'] for e in entities if e['id'] == entity_id), token['text'])
                                
                                # В пассивных конструкциях obl с творительным падежом является агентом
                                feats = action_token['feats']
                                token_feats = token['feats']
                                if (feats.get('Voice') == 'Pass' and 
                                    token_feats.get('Case') == 'Ins'):
                                    role = 'subject'  # Агент в пассивной конструкции
                                else:
                                    role = 'llm_analysis_needed'  # Передаем LLM для уточнения
                                
                                participants.append({
                                    'entity_id': entity_id,
                                    'entity_text': entity_text,  # Добавляем текст для удобства чтения
                                    'role': role
                                })
                
                # Если найдены участники, создаем отношение
                if participants:
                    # Удаляем дубликаты по (entity_id, role)
                    unique_participants = []
                    seen = set()
                    for p in participants:
                        key = (p['entity_id'], p['role'])
                        if key not in seen:
                            unique_participants.append(p)
                            seen.add(key)
                    relations.append({
                        'action_id': action_id,
                        'action_text': action_text,
                        'participants': unique_participants
                    })
        
        self.logger.info(f"Алгоритмический анализ завершен. Найдено {len(relations)} отношений.")
        return relations
    
    def _determine_object_role(self, action_token, object_token) -> str:
        """
        Определяет роль объекта на основе залога глагола
        """
        # Анализируем морфологические признаки глагола
        feats = action_token['feats']
        
        # Если есть признак залога, используем его
        if 'Voice' in feats:
            if feats['Voice'] == 'Pass':
                return 'patient'  # В пассивном залоге объект становится пациенсом
            else:
                return 'object'   # В активном залоге - обычный объект
        
        # По умолчанию считаем объектом
        return 'object'
    
    def _analyze_llm_participants(self, text: str, entities: List[Dict], actions: List[Dict], 
                                existing_relations: List[Dict]) -> List[Dict]:
        """
        LLM анализ сложных ролей участников
        """
        self.logger.info("Выполняем LLM анализ сложных ролей...")
        
        if not self.llm_client:
            self.logger.warning("LLM клиент не инициализирован, пропускаем LLM анализ")
            return []
        
        relations = []
        
        # Создаем промпт для LLM
        prompt = self._create_participants_prompt(text, entities, actions, existing_relations)
        
        try:
            # Отправляем запрос к LLM
            response = self.llm_client.generate_response(prompt)
            
            # Парсим ответ
            llm_relations = self._parse_llm_participants_response(response, entities, actions)
            relations.extend(llm_relations)
            
            self.logger.info(f"LLM анализ завершен. Найдено {len(llm_relations)} дополнительных отношений.")
            
        except Exception as e:
            self.logger.error(f"Ошибка при LLM анализе участников: {e}")
        
        return relations
    
    def _create_participants_prompt(self, text: str, entities: List[Dict], actions: List[Dict], 
                                  existing_relations: List[Dict]) -> str:
        """
        Создает промпт для LLM анализа участников действий
        """
        # Загружаем базовый промпт из файла
        base_prompt = self._load_prompt_template('relations_prompt.txt')
        
        if not base_prompt:
            # Используем встроенный промпт если файл не найден
            base_prompt = """
Ты - эксперт по лингвистическому анализу. Проанализируй текст и найди отношения между действиями и сущностями.

Исходный текст:
{text}

Найденные сущности:
{entities}

Найденные действия:
{actions}

Уже найденные роли (алгоритмическим методом):
{existing_relations}

Возможные роли для поиска:
- instrument (инструмент, средство)
- location (место)
- time (время)
- purpose (цель)
- cause (причина)
- condition (условие)
- start_condition (начальное условие)
- stop_condition (конечное условие)
- direction (направление)
- focus (фокус внимания)
- other (другие роли)

Проанализируй текст и найди дополнительные роли участников. Верни результат в формате JSON:

{{
    "relations": [
        {{
            "action_id": "action_id",
            "action_text": "текст действия",
            "participants": [
                {{
                    "entity_id": "entity_id",
                    "role": "найденная_роль",
                    "token_text": "текст токена",
                    "analysis_method": "llm",
                    "confidence": 0.9,
                    "explanation": "объяснение выбора роли"
                }}
            ]
        }}
    ]
}}

Обрати внимание:
1. Ищи только те роли, которые не были найдены алгоритмически
2. Учитывай контекст и семантику
3. Указывай уровень уверенности (confidence) от 0.0 до 1.0
4. Давай краткое объяснение выбора роли
"""
        
        # Формируем данные для подстановки
        entities_text = ""
        for entity in entities:
            entities_text += f"- {entity['id']}: {entity['text']}\n"
        
        actions_text = ""
        for action in actions:
            actions_text += f"- {action['id']}: {action['text']}\n"
        
        existing_relations_text = ""
        for relation in existing_relations:
            action_text = relation['action_text']
            participants = relation['participants']
            existing_relations_text += f"- Действие '{action_text}':\n"
            for participant in participants:
                entity = next((e for e in entities if e['id'] == participant['entity_id']), None)
                if entity:
                    existing_relations_text += f"  * {entity['text']} - {participant['role']}\n"
        
        # Подставляем данные в промпт
        prompt = base_prompt.format(
            text=text,
            entities=entities_text,
            actions=actions_text,
            existing_relations=existing_relations_text
        )
        
        return prompt
    
    def _parse_llm_participants_response(self, response: str, entities: List[Dict], actions: List[Dict]) -> List[Dict]:
        """
        Парсит ответ LLM для участников действий
        """
        relations = []
        
        data = self._parse_llm_json_response(response)
        if not data:
            return relations
        
        if 'relations' in data:
            for relation_data in data['relations']:
                action_id = relation_data.get('action_id')
                action_text = relation_data.get('action_text')
                participants = relation_data.get('participants', [])
                
                # Проверяем валидность данных
                if not action_id or not action_text:
                    continue
                
                # Проверяем, что действие существует
                action_exists = any(a['id'] == action_id for a in actions)
                if not action_exists:
                    continue
                
                # Проверяем участников
                valid_participants = []
                for participant in participants:
                    entity_id = participant.get('entity_id')
                    role = participant.get('role')
                    
                    # Проверяем, что сущность существует
                    entity_exists = any(e['id'] == entity_id for e in entities)
                    if entity_exists and role in self.llm_roles:
                        valid_participants.append(participant)
                
                if valid_participants:
                    relations.append({
                        'action_id': action_id,
                        'action_text': action_text,
                        'participants': valid_participants
                    })
        
        return relations
    
    def _extract_aux_features(self, action_token, combined_tokens) -> Dict:
        """
        Извлекает вспомогательные признаки глагола
        """
        aux_verbs = []
        phase_aspect = None
        
        for token in combined_tokens:
            if token['head_id'] == action_token['id'] and token['rel'] == 'aux':
                aux_lemma = self._get_lemma(token['text'])
                aux_verbs.append(token['text'])
                
                # Определяем фазовый аспект
                if aux_lemma in ['начать', 'стать', 'продолжить', 'кончить', 'перестать']:
                    phase_aspect = aux_lemma
                elif aux_lemma in ['быть', 'стать']:
                    phase_aspect = 'copula'
        
        if aux_verbs:
            return {
                'aux_verbs': aux_verbs,
                'phase_aspect': phase_aspect
            }
        
        return {}
    
    def _get_lemma(self, token_text: str) -> str:
        """
        Получает лемму токена с помощью pymorphy
        """
        if token_text in self.lemma_cache:
            return self.lemma_cache[token_text]
        
        parsed = self.pymorphy.parse(token_text)
        if parsed:
            lemma = parsed[0].normal_form
            self.lemma_cache[token_text] = lemma
            return lemma
        return token_text
    
    def _find_entity_by_token_mapping(self, token, entity_token_mapping: Dict, action_token_id: str = None, combined_tokens: List = None) -> Optional[str]:
        """
        Находит сущность по токену используя предварительно созданное отображение
        с дополнительной проверкой синтаксической связи с действием
        
        Args:
            token: Токен для поиска
            entity_token_mapping: Словарь {token_text: [entity_ids]}
            action_token_id: ID токена действия для проверки синтаксической связи
            combined_tokens: Список всех токенов в предложении для проверки связей
            
        Returns:
            ID сущности или None
        """
        token_text = token['text']
        
        # Ищем в отображении токенов
        if token_text in entity_token_mapping:
            entity_ids = entity_token_mapping[token_text]
            
            # Если есть только одна сущность с этим токеном, возвращаем её
            if len(entity_ids) == 1:
                return entity_ids[0]
            
            # Если несколько сущностей содержат этот токен, нужно выбрать правильную
            # Проверяем синтаксическую связь с действием
            if action_token_id and combined_tokens:
                # Проверяем, что токен действительно связан с действием синтаксически
                if token['head_id'] == action_token_id:
                    # Токен синтаксически связан с действием, возвращаем первую подходящую сущность
                    return entity_ids[0]
                else:
                    # Токен не связан с действием синтаксически, пропускаем
                    return None
            
            # Если нет информации о синтаксической связи, возвращаем первую сущность
            return entity_ids[0]
        
        return None 
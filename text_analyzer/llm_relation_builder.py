from typing import Dict, List, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.backends.ollama_client import OllamaClient
from src.utils.logger import setup_logger
import json
import re


class LLMRelationBuilder:
    """Класс для построения расширенного списка отношений action/participant с использованием LLM"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация LLM сборщика отношений"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        # Ленивая инициализация LLM клиента
        self.llm_client = None
        self._llm_initialized = False
        
        # Расширенные типы отношений
        self.extended_relation_types = {
            'agent',           # Кто выполняет действие
            'patient',         # На кого/что направлено действие
            'recipient',       # Кому/чему направлено действие
            'location',        # Где происходит действие
            'time',            # Когда происходит действие
            'manner',          # Как происходит действие
            'instrument',      # С помощью чего выполняется действие
            'purpose',         # С какой целью выполняется действие
            'result',          # Результат действия
            'cause',           # Причина действия
            'condition',       # Условие действия
            'beneficiary',     # В чью пользу выполняется действие
            'source',          # Откуда/от кого
            'destination',     # Куда/к кому
            'material',        # Из чего сделано/состоит
            'part',            # Часть чего-то
            'attribute',       # Свойство/характеристика
            'measure',         # Количество/мера
            'topic',           # Тема/предмет обсуждения
            'content'          # Содержание
        }
    
    def _initialize_llm_client(self):
        """Ленивая инициализация LLM клиента при необходимости"""
        if not self._llm_initialized:
            try:
                self.llm_client = OllamaClient(
                    base_url="http://localhost:8985"
                )
                self._llm_initialized = True
                self.logger.info("LLM клиент для расширенных отношений инициализирован")
            except Exception as e:
                self.logger.error(f"Не удалось инициализировать LLM клиент для расширенных отношений: {e}")
                raise RuntimeError(f"Критическая ошибка: не удалось инициализировать LLM клиент для расширенных отношений: {e}")
    
    def build_extended_relations(self, tokens: Dict, sentences: Dict, 
                               entities: List[Dict], actions: List[Dict], 
                               base_relations: List[Dict]) -> Dict:
        """
        Строит расширенный список отношений с использованием LLM
        
        Args:
            tokens: Словарь токенов
            sentences: Словарь предложений
            entities: Список сущностей
            actions: Список действий
            base_relations: Базовые отношения (для дополнения)
            
        Returns:
            Dict с расширенными отношениями
        """
        self.logger.info("=== Построение расширенных отношений с LLM ===")
        
        # Инициализируем LLM клиент при необходимости
        self._initialize_llm_client()
        
        if not self.llm_client:
            self.logger.warning("LLM клиент недоступен, возвращаем базовые отношения")
            return {
                'relations': base_relations,
                'relation_count': len(base_relations),
                'extended_count': 0
            }
        
        extended_relations = base_relations.copy()
        extended_count = 0
        
        # Группируем по предложениям
        for sentence_id, sentence_data in sentences.items():
            sentence_tokens = [tokens[token_id] for token_id in sentence_data['token_ids']]
            sentence_text = sentence_data['text']
            
            # Находим действия и сущности в предложении
            sentence_actions = [a for a in actions if a['sentence_id'] == sentence_id]
            sentence_entities = [e for e in entities if e['sentence_id'] == sentence_id]
            
            if sentence_actions and sentence_entities:
                # Анализируем предложение с помощью LLM
                llm_relations = self._analyze_sentence_with_llm(
                    sentence_text, sentence_actions, sentence_entities, sentence_id
                )
                
                # Добавляем новые отношения
                for relation in llm_relations:
                    if not self._relation_exists(relation, extended_relations):
                        extended_relations.append(relation)
                        extended_count += 1
        
        self.logger.info(f"Расширенные отношения построены. Добавлено новых отношений: {extended_count}")
        
        return {
            'relations': extended_relations,
            'relation_count': len(extended_relations),
            'extended_count': extended_count
        }
    
    def _analyze_sentence_with_llm(self, sentence_text: str, actions: List[Dict], 
                                 entities: List[Dict], sentence_id: str) -> List[Dict]:
        """
        Анализирует предложение с помощью LLM для поиска дополнительных отношений
        
        Args:
            sentence_text: Текст предложения
            actions: Действия в предложении
            entities: Сущности в предложении
            sentence_id: ID предложения
            
        Returns:
            List[Dict]: Список дополнительных отношений
        """
        relations = []
        
        try:
            # Формируем промпт для LLM
            prompt = self._create_relation_analysis_prompt(sentence_text, actions, entities)
            
            # Получаем ответ от LLM
            response = self.llm_client.generate(prompt)
            
            # Парсим ответ
            parsed_relations = self._parse_llm_relation_response(response, actions, entities, sentence_id)
            
            relations.extend(parsed_relations)
            
        except Exception as e:
            self.logger.warning(f"Ошибка при LLM анализе предложения '{sentence_text}': {e}")
        
        return relations
    
    def _create_relation_analysis_prompt(self, sentence_text: str, actions: List[Dict], 
                                       entities: List[Dict]) -> str:
        """
        Создает промпт для анализа отношений
        
        Args:
            sentence_text: Текст предложения
            actions: Действия в предложении
            entities: Сущности в предложении
            
        Returns:
            str: Промпт для LLM
        """
        # Формируем списки действий и сущностей
        actions_info = []
        for action in actions:
            actions_info.append(f"  - {action['id']}: {action['text']} -> {action['normalized_text']}")
        
        entities_info = []
        for entity in entities:
            entities_info.append(f"  - {entity['id']}: {entity['text']} ({entity['category']})")
        
        prompt = f"""Проанализируй предложение и найди все возможные отношения между действиями и сущностями.

Предложение: "{sentence_text}"

Действия:
{chr(10).join(actions_info)}

Сущности:
{chr(10).join(entities_info)}

Возможные типы отношений:
- agent: кто выполняет действие
- patient: на кого/что направлено действие
- recipient: кому/чему направлено действие
- location: где происходит действие
- time: когда происходит действие
- manner: как происходит действие
- instrument: с помощью чего выполняется действие
- purpose: с какой целью выполняется действие
- result: результат действия
- cause: причина действия
- condition: условие действия
- beneficiary: в чью пользу выполняется действие
- source: откуда/от кого
- destination: куда/к кому
- material: из чего сделано/состоит
- part: часть чего-то
- attribute: свойство/характеристика
- measure: количество/мера
- topic: тема/предмет обсуждения
- content: содержание

Для каждого найденного отношения ответь в формате JSON:
{{
    "action_id": "id_действия",
    "entity_id": "id_сущности",
    "relation_type": "тип_отношения",
    "confidence": 0.0-1.0,
    "explanation": "краткое_объяснение"
}}

Ответь только JSON массивом объектов."""
        
        return prompt
    
    def _parse_llm_relation_response(self, response: str, actions: List[Dict], 
                                   entities: List[Dict], sentence_id: str) -> List[Dict]:
        """
        Парсит ответ LLM для отношений
        
        Args:
            response: Ответ от LLM
            actions: Действия в предложении
            entities: Сущности в предложении
            sentence_id: ID предложения
            
        Returns:
            List[Dict]: Список отношений
        """
        relations = []
        
        try:
            # Пытаемся извлечь JSON из ответа
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                parsed_results = json.loads(json_str)
                
                for result in parsed_results:
                    # Проверяем валидность
                    if self._validate_relation_result(result, actions, entities):
                        relation = {
                            'id': f"r_llm_{len(relations) + 1}",
                            'action_id': result['action_id'],
                            'participant_id': result['entity_id'],
                            'relation_type': result['relation_type'],
                            'confidence': result.get('confidence', 0.7),
                            'source': 'llm_analysis',
                            'sentence_id': sentence_id,
                            'explanation': result.get('explanation', '')
                        }
                        
                        relations.append(relation)
                        
                        self.logger.debug(
                            f"LLM нашел отношение: {result['action_id']} --{result['relation_type']}--> {result['entity_id']} "
                            f"(объяснение: {result.get('explanation', '')})"
                        )
        
        except Exception as e:
            self.logger.warning(f"Ошибка при парсинге LLM ответа: {e}")
        
        return relations
    
    def _validate_relation_result(self, result: Dict, actions: List[Dict], 
                                entities: List[Dict]) -> bool:
        """
        Проверяет валидность результата отношения
        
        Args:
            result: Результат от LLM
            actions: Действия в предложении
            entities: Сущности в предложении
            
        Returns:
            bool: Валидность результата
        """
        # Проверяем наличие обязательных полей
        required_fields = ['action_id', 'entity_id', 'relation_type']
        for field in required_fields:
            if field not in result:
                return False
        
        # Проверяем существование действия
        action_exists = any(a['id'] == result['action_id'] for a in actions)
        if not action_exists:
            return False
        
        # Проверяем существование сущности
        entity_exists = any(e['id'] == result['entity_id'] for e in entities)
        if not entity_exists:
            return False
        
        # Проверяем тип отношения
        if result['relation_type'] not in self.extended_relation_types:
            return False
        
        # Проверяем уверенность
        confidence = result.get('confidence', 0.7)
        if not (0.0 <= confidence <= 1.0):
            return False
        
        return True
    
    def _relation_exists(self, new_relation: Dict, existing_relations: List[Dict]) -> bool:
        """
        Проверяет, существует ли уже такое отношение
        
        Args:
            new_relation: Новое отношение
            existing_relations: Существующие отношения
            
        Returns:
            bool: Существует ли отношение
        """
        for existing in existing_relations:
            if (existing['action_id'] == new_relation['action_id'] and
                existing['participant_id'] == new_relation['participant_id'] and
                existing['relation_type'] == new_relation['relation_type']):
                return True
        return False 
from typing import Dict, List, Set
from src.utils.logger import setup_logger


class RelationBuilder:
    """Класс для построения базовых отношений action/participant на основе типов связей"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация сборщика отношений"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        # Определяем типы связей для участников действий
        self.participant_relations = {
            'nsubj',      # Подлежащее (кто выполняет действие)
            'nsubj:pass', # Подлежащее в пассивном залоге
            'obj',        # Прямое дополнение (на кого/что направлено действие)
            'iobj',       # Косвенное дополнение (кому/чему)
            'obl',        # Обстоятельство (где/когда/как)
            'obl:agent',  # Агент в пассивном залоге
            'xcomp',      # Дополнение-инфинитив
            'ccomp'       # Придаточное предложение
        }
    
    def build_relations(self, tokens: Dict, sentences: Dict, entities: List[Dict], actions: List[Dict]) -> Dict:
        """
        Строит базовые отношения action/participant на основе синтаксических связей
        
        Args:
            tokens: Словарь токенов
            sentences: Словарь предложений
            entities: Список сущностей
            actions: Список действий
            
        Returns:
            Dict с созданными отношениями
        """
        self.logger.info("=== Построение базовых отношений action/participant ===")
        
        relations = []
        relation_id_counter = 1
        
        # Создаем словари для быстрого поиска
        entity_by_token = self._create_entity_by_token_mapping(entities)
        action_by_token = self._create_action_by_token_mapping(actions)
        
        # Группируем токены по предложениям
        for sentence_id, sentence_data in sentences.items():
            sentence_tokens = [tokens[token_id] for token_id in sentence_data['token_ids']]
            
            # Строим отношения для каждого предложения
            sentence_relations = self._build_relations_for_sentence(
                sentence_tokens, entity_by_token, action_by_token, relation_id_counter
            )
            
            # Обновляем счетчик
            relation_id_counter += len(sentence_relations)
            
            # Добавляем отношения в общий список
            relations.extend(sentence_relations)
        
        self.logger.info(f"Построение отношений завершено. Создано отношений: {len(relations)}")
        
        return {
            'relations': relations,
            'relation_count': len(relations)
        }
    
    def _create_entity_by_token_mapping(self, entities: List[Dict]) -> Dict[str, str]:
        """
        Создает отображение token_id -> entity_id
        
        Args:
            entities: Список сущностей
            
        Returns:
            Dict: token_id -> entity_id
        """
        mapping = {}
        for entity in entities:
            for token_id in entity.get('token_ids', []):
                mapping[token_id] = entity['id']
        return mapping
    
    def _create_action_by_token_mapping(self, actions: List[Dict]) -> Dict[str, str]:
        """
        Создает отображение token_id -> action_id
        
        Args:
            actions: Список действий
            
        Returns:
            Dict: token_id -> action_id
        """
        mapping = {}
        for action in actions:
            for token_id in action.get('token_ids', []):
                mapping[token_id] = action['id']
        return mapping
    
    def _build_relations_for_sentence(self, sentence_tokens: List[Dict], 
                                    entity_by_token: Dict[str, str], 
                                    action_by_token: Dict[str, str], 
                                    start_relation_id: int) -> List[Dict]:
        """
        Строит отношения для одного предложения
        
        Args:
            sentence_tokens: Токены предложения
            entity_by_token: Отображение token_id -> entity_id
            action_by_token: Отображение token_id -> action_id
            start_relation_id: Начальный ID для отношений
            
        Returns:
            List[Dict]: Список отношений
        """
        relations = []
        relation_id_counter = start_relation_id
        
        # Находим все действия в предложении
        actions_in_sentence = []
        for token_data in sentence_tokens:
            if token_data['id'] in action_by_token:
                action_id = action_by_token[token_data['id']]
                actions_in_sentence.append((token_data, action_id))
        
        # Для каждого действия ищем участников
        for action_token, action_id in actions_in_sentence:
            participants = self._find_participants_for_action(
                action_token, sentence_tokens, entity_by_token
            )
            
            # Создаем отношения для каждого участника
            for participant_info in participants:
                relation = {
                    'id': f"r_{relation_id_counter}",
                    'action_id': action_id,
                    'participant_id': participant_info['entity_id'],
                    'relation_type': participant_info['relation_type'],
                    'syntactic_relation': participant_info['syntactic_relation'],
                    'confidence': participant_info['confidence'],
                    'source': 'syntax_analysis',
                    'sentence_id': action_token['sentence_id']
                }
                
                relations.append(relation)
                relation_id_counter += 1
                
                self.logger.debug(
                    f"Создано отношение: {action_id} --{participant_info['relation_type']}--> {participant_info['entity_id']} "
                    f"(синтаксическая связь: {participant_info['syntactic_relation']})"
                )
        
        return relations
    
    def _find_participants_for_action(self, action_token: Dict, sentence_tokens: List[Dict], 
                                    entity_by_token: Dict[str, str]) -> List[Dict]:
        """
        Находит участников для конкретного действия
        
        Args:
            action_token: Токен действия
            sentence_tokens: Все токены предложения
            entity_by_token: Отображение token_id -> entity_id
            
        Returns:
            List[Dict]: Список участников с информацией о связях
        """
        participants = []
        action_head_id = action_token['syntax']['head_id']
        
        # Ищем токены, которые зависят от действия
        for token_data in sentence_tokens:
            if token_data['syntax']['head_id'] == action_head_id:
                syntactic_relation = token_data['syntax']['relation']
                
                # Проверяем, является ли это связью участника
                if syntactic_relation in self.participant_relations:
                    # Проверяем, есть ли у этого токена связанная сущность
                    if token_data['id'] in entity_by_token:
                        entity_id = entity_by_token[token_data['id']]
                        
                        # Определяем тип отношения
                        relation_type = self._determine_relation_type(syntactic_relation)
                        
                        # Определяем уверенность
                        confidence = self._calculate_confidence(syntactic_relation)
                        
                        participants.append({
                            'entity_id': entity_id,
                            'relation_type': relation_type,
                            'syntactic_relation': syntactic_relation,
                            'confidence': confidence
                        })
        
        return participants
    
    def _determine_relation_type(self, syntactic_relation: str) -> str:
        """
        Определяет тип отношения на основе синтаксической связи
        
        Args:
            syntactic_relation: Синтаксическая связь
            
        Returns:
            str: Тип отношения
        """
        relation_mapping = {
            'nsubj': 'agent',           # Кто выполняет действие
            'nsubj:pass': 'patient',    # На кого направлено действие (пассив)
            'obj': 'patient',           # На кого/что направлено действие
            'iobj': 'recipient',        # Кому/чему направлено действие
            'obl': 'location',          # Где происходит действие
            'obl:agent': 'agent',       # Кто выполняет действие (пассив)
            'xcomp': 'result',          # Результат действия
            'ccomp': 'content'          # Содержание действия
        }
        
        return relation_mapping.get(syntactic_relation, 'participant')
    
    def _calculate_confidence(self, syntactic_relation: str) -> float:
        """
        Рассчитывает уверенность в отношении на основе синтаксической связи
        
        Args:
            syntactic_relation: Синтаксическая связь
            
        Returns:
            float: Уверенность (0.0 - 1.0)
        """
        confidence_mapping = {
            'nsubj': 0.95,        # Высокая уверенность для подлежащего
            'nsubj:pass': 0.90,   # Высокая уверенность для пассивного подлежащего
            'obj': 0.95,          # Высокая уверенность для прямого дополнения
            'iobj': 0.85,         # Средняя уверенность для косвенного дополнения
            'obl': 0.70,          # Низкая уверенность для обстоятельства
            'obl:agent': 0.90,    # Высокая уверенность для агента в пассиве
            'xcomp': 0.80,        # Средняя уверенность для дополнения-инфинитива
            'ccomp': 0.75         # Средняя уверенность для придаточного
        }
        
        return confidence_mapping.get(syntactic_relation, 0.5) 
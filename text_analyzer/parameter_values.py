from typing import List, Dict, Optional
from .relations_base import BaseRelationsAnalyzer

class ParameterValuesAnalyzer(BaseRelationsAnalyzer):
    """Анализатор параметров-значений"""
    
    def __init__(self, data_path: str = 'data/', llama_server_url: Optional[str] = None):
        """Инициализация анализатора параметров-значений"""
        super().__init__(data_path, llama_server_url)
    
    def analyze_parameters(self, text: str, entities: List[Dict], actions: List[Dict]) -> List[Dict]:
        """
        Анализ отношений параметр-значение (parameter/values)
        Комбинированный подход: алгоритмические методы + LLM
        
        Args:
            text: Обработанный текст
            entities: Список сущностей
            actions: Список действий
            
        Returns:
            Список отношений параметр-значение
        """
        self.logger.info("Анализируем отношения параметр-значение...")
        
        relations = []
        
        # Проверяем, что текст не пустой
        if not text or not text.strip():
            return relations
        
        # Шаг 1: Алгоритмический анализ
        algorithmic_relations = self._analyze_algorithmic_parameters(text, entities, actions)
        relations.extend(algorithmic_relations)
        
        # Шаг 2: LLM анализ
        if self.llm_client:
            llm_relations = self._analyze_llm_parameters(text, entities, actions, algorithmic_relations)
            relations.extend(llm_relations)
        
        return relations
    
    def _analyze_algorithmic_parameters(self, text: str, entities: List[Dict], actions: List[Dict]) -> List[Dict]:
        """
        Алгоритмический анализ параметров-значений
        """
        self.logger.info("Выполняем алгоритмический анализ параметров...")
        
        relations = []
        
        sents, sent_texts = self._prepare_text_for_analysis(text)
        
        if not sent_texts:
            return relations
        
        syntax_markup_iter = self.syntax.map(sent_texts)
        morph_markup_iter = self.morph.map(sent_texts)
        
        # Создаем словари для поиска сущностей в тексте
        entity_positions = self._find_entity_positions(text, entities)
        
        for syntax_markup, morph_markup in zip(syntax_markup_iter, morph_markup_iter):
            combined_tokens = self._get_combined_tokens(syntax_markup, morph_markup)
            dependents = self._build_dependents_dict(combined_tokens)
            
            # Ищем числовые параметры
            for token in combined_tokens:
                if token.pos == 'NUM':
                    # Ищем существительное, к которому относится число
                    head = next((t for t in combined_tokens if int(t.id) == int(token.head_id)), None)
                    if head and head.pos in ['NOUN', 'PROPN']:
                        parameter_entity_id = self._find_entity_by_token(head, entities, entity_positions)
                        if parameter_entity_id:
                            relations.append({
                                'parameter_entity_id': parameter_entity_id,
                                'parameter_text': head.text,
                                'value': token.text,
                                'value_type': 'numeric',
                                'relation_type': 'nummod',
                                'analysis_method': 'algorithmic'
                            })
                
                # Ищем прилагательные как значения параметров
                elif token.pos == 'ADJ':
                    head = next((t for t in combined_tokens if int(t.id) == int(token.head_id)), None)
                    if head and head.pos in ['NOUN', 'PROPN']:
                        parameter_entity_id = self._find_entity_by_token(head, entities, entity_positions)
                        if parameter_entity_id:
                            relations.append({
                                'parameter_entity_id': parameter_entity_id,
                                'parameter_text': head.text,
                                'value': token.text,
                                'value_type': 'qualitative',
                                'relation_type': 'amod',
                                'analysis_method': 'algorithmic'
                            })
                
                # Ищем наречия как значения параметров действий
                elif token.pos == 'ADV':
                    head = next((t for t in combined_tokens if int(t.id) == int(token.head_id)), None)
                    if head and head.pos == 'VERB':
                        # Находим действие
                        action_id = self._find_action_by_token(head, actions)
                        if action_id:
                            relations.append({
                                'action_id': action_id,
                                'parameter_name': 'manner',
                                'value': token.text,
                                'value_type': 'adverbial',
                                'relation_type': 'advmod',
                                'analysis_method': 'algorithmic'
                            })
        
        self.logger.info(f"Алгоритмический анализ параметров завершен. Найдено {len(relations)} отношений.")
        return relations
    
    def _analyze_llm_parameters(self, text: str, entities: List[Dict], actions: List[Dict], 
                              existing_relations: List[Dict]) -> List[Dict]:
        """
        LLM анализ параметров-значений
        """
        self.logger.info("Выполняем LLM анализ параметров...")
        
        if not self.llm_client:
            self.logger.warning("LLM клиент не инициализирован, пропускаем LLM анализ параметров")
            return []
        
        relations = []
        
        # Создаем промпт для LLM
        prompt = self._create_parameters_prompt(text, entities, actions, existing_relations)
        
        try:
            # Отправляем запрос к LLM
            response = self.llm_client.generate_response(prompt)
            
            # Парсим ответ
            llm_relations = self._parse_llm_parameters_response(response, entities, actions)
            relations.extend(llm_relations)
            
            self.logger.info(f"LLM анализ параметров завершен. Найдено {len(llm_relations)} дополнительных отношений.")
            
        except Exception as e:
            self.logger.error(f"Ошибка при LLM анализе параметров: {e}")
        
        return relations
    
    def _create_parameters_prompt(self, text: str, entities: List[Dict], actions: List[Dict], 
                                existing_relations: List[Dict]) -> str:
        """
        Создает промпт для LLM анализа параметров
        """
        # Загружаем базовый промпт из файла
        base_prompt = self._load_prompt_template('parameters_prompt.txt')
        
        if not base_prompt:
            # Используем встроенный промпт если файл не найден
            base_prompt = """
Ты - эксперт по лингвистическому анализу. Проанализируй текст и найди дополнительные отношения параметр-значение, которые не были выявлены алгоритмическими методами.

Исходный текст:
{text}

Найденные сущности:
{entities}

Найденные действия:
{actions}

Уже найденные параметры (алгоритмическим методом):
{existing_parameters}

Ищи дополнительные параметры и их значения, такие как:
- Размеры, измерения
- Временные характеристики
- Количественные показатели
- Качественные характеристики
- Условия и ограничения
- Цели и мотивы
- Причины и следствия

Верни результат в формате JSON:

{{
    "parameters": [
        {{
            "entity_id": "entity_id" (если параметр относится к сущности),
            "action_id": "action_id" (если параметр относится к действию),
            "parameter_name": "название_параметра",
            "value": "значение",
            "value_type": "тип_значения",
            "analysis_method": "llm",
            "confidence": 0.9,
            "explanation": "объяснение"
        }}
    ]
}}

Обрати внимание:
1. Ищи только те параметры, которые не были найдены алгоритмически
2. Учитывай контекст и семантику
3. Указывай уровень уверенности (confidence) от 0.0 до 1.0
4. Давай краткое объяснение
"""
        
        # Формируем данные для подстановки
        entities_text = ""
        for entity in entities:
            entities_text += f"- {entity['id']}: {entity['text']}\n"
        
        actions_text = ""
        for action in actions:
            actions_text += f"- {action['id']}: {action['text']}\n"
        
        existing_parameters_text = ""
        for relation in existing_relations:
            if 'parameter_entity_id' in relation:
                entity = next((e for e in entities if e['id'] == relation['parameter_entity_id']), None)
                if entity:
                    existing_parameters_text += f"- {entity['text']} = {relation['value']} ({relation['value_type']})\n"
            elif 'action_id' in relation:
                action = next((a for a in actions if a['id'] == relation['action_id']), None)
                if action:
                    existing_parameters_text += f"- {action['text']} ({relation['parameter_name']}) = {relation['value']}\n"
        
        # Подставляем данные в промпт
        prompt = base_prompt.format(
            text=text,
            entities=entities_text,
            actions=actions_text,
            existing_parameters=existing_parameters_text
        )
        
        return prompt
    
    def _parse_llm_parameters_response(self, response: str, entities: List[Dict], actions: List[Dict]) -> List[Dict]:
        """
        Парсит ответ LLM для параметров
        """
        relations = []
        
        data = self._parse_llm_json_response(response)
        if not data:
            return relations
        
        if 'parameters' in data:
            for param_data in data['parameters']:
                entity_id = param_data.get('entity_id')
                action_id = param_data.get('action_id')
                parameter_name = param_data.get('parameter_name')
                value = param_data.get('value')
                
                # Проверяем валидность данных
                if not parameter_name or not value:
                    continue
                
                # Проверяем, что сущность или действие существует
                if entity_id:
                    entity_exists = any(e['id'] == entity_id for e in entities)
                    if not entity_exists:
                        continue
                elif action_id:
                    action_exists = any(a['id'] == action_id for a in actions)
                    if not action_exists:
                        continue
                else:
                    continue  # Должна быть либо сущность, либо действие
                
                relations.append(param_data)
        
        return relations 
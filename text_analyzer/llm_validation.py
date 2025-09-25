from typing import List, Dict, Optional, Tuple
import json
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG, MODALITY_CONFIG
from .relations_base import BaseRelationsAnalyzer
from src.utils.logger import setup_logger

class LLMValidationAnalyzer(BaseRelationsAnalyzer):
    """Анализатор валидации результатов с помощью LLM"""
    
    def __init__(self, data_path: str = 'data/', llama_server_url: Optional[str] = None):
        """Инициализация анализатора валидации"""
        super().__init__(data_path, llama_server_url)
        self.logger = setup_logger(__name__)
        
        # Определение этапов валидации
        self.validation_stages = {
            'comprehensive_analysis': {
                'name': 'Comprehensive Linguistic Analysis',
                'description': 'Комплексный анализ: герундии, категории, лингвистические признаки'
            },
            'redistribution': {
                'name': 'Entity-Action Redistribution', 
                'description': 'Перераспределение сущностей и действий'
            },
            'completeness_check': {
                'name': 'Completeness Check',
                'description': 'Проверка полноты после перераспределения'
            },
            'relation_validation': {
                'name': 'Relation Validation',
                'description': 'Валидация связей и ролей'
            }
        }
    
    def validate_analysis(self, text: str, entities: List[Dict], actions: List[Dict], 
                         relations: List[Dict], syntax_data: Dict = None) -> Dict:
        """
        Полная валидация результатов анализа с помощью LLM
        
        Args:
            text: Исходный текст
            entities: Список сущностей
            actions: Список действий
            relations: Список отношений
            syntax_data: Синтаксические данные (опционально)
            
        Returns:
            Результаты валидации по всем этапам
        """
        self.logger.info("Начинаем LLM валидацию результатов анализа...")
        
        validation_results = {
            'original_data': {
                'text': text,
                'entities': entities,
                'actions': actions,
                'relations': relations
            },
            'stages': {},
            'final_recommendations': []
        }
        
        # Этап 1: Комплексный лингвистический анализ
        stage1_result = self._comprehensive_linguistic_analysis(text, entities, actions, relations)
        validation_results['stages']['stage1_comprehensive_analysis'] = stage1_result
        
        # Этап 2: Перераспределение (если есть рекомендации)
        if stage1_result.get('gerunds_found') or stage1_result.get('category_changes'):
            stage2_result = self._entity_action_redistribution(
                text, entities, actions, relations, stage1_result
            )
            validation_results['stages']['stage2_redistribution'] = stage2_result
        else:
            validation_results['stages']['stage2_redistribution'] = {
                'completed': True,
                'success': True,
                'result': {'message': 'Перераспределение не требуется'}
            }
        
        # Этап 3: Проверка полноты
        stage3_result = self._completeness_check(text, entities, actions, relations, validation_results)
        validation_results['stages']['stage3_completeness_check'] = stage3_result
        
        # Этап 4: Валидация связей
        stage4_result = self._relation_validation(text, entities, actions, relations, validation_results)
        validation_results['stages']['stage4_relation_validation'] = stage4_result
        
        # Формируем финальные рекомендации
        validation_results['final_recommendations'] = self._generate_final_recommendations(validation_results)
        
        self.logger.info("LLM валидация завершена")
        return validation_results
    
    def _comprehensive_linguistic_analysis(self, text: str, entities: List[Dict], 
                                         actions: List[Dict], relations: List[Dict]) -> Dict:
        """
        Этап 1: Комплексный лингвистический анализ
        - Выявление герундиев
        - Уточнение категорий (включая tech subcategories)
        - Анализ лингвистических признаков (modality, negation, aspect)
        """
        self.logger.info("Выполняем комплексный лингвистический анализ...")
        
        if not self.llm_client:
            self.logger.warning("LLM клиент не инициализирован, пропускаем анализ")
            return {
                'completed': True,
                'success': False,
                'error': 'LLM клиент не инициализирован'
            }
        
        try:
            # Создаем промпт для комплексного анализа
            prompt = self._create_comprehensive_analysis_prompt(text, entities, actions, relations)
            
            # Логируем промпт для отладки
            self.logger.debug(f"Промпт для LLM (первые 500 символов): {prompt[:500]}...")
            if len(prompt) > 500:
                self.logger.debug(f"Полный промпт сохранен в результатах (длина: {len(prompt)} символов)")
            
            # Отправляем запрос к LLM
            response = self.llm_client.generate_response(prompt)
            
            # Логируем ответ модели для отладки
            self.logger.debug(f"Ответ LLM (первые 500 символов): {response[:500]}...")
            if len(response) > 500:
                self.logger.debug(f"Полный ответ LLM сохранен в результатах (длина: {len(response)} символов)")
            
            # Парсим ответ
            analysis_result = self._parse_comprehensive_analysis_response(response, entities, actions)
            
            # Логируем результаты парсинга
            self.logger.debug(f"Результаты парсинга: герундиев={len(analysis_result.get('gerunds', []))}, "
                           f"изменений категорий={len(analysis_result.get('category_changes', []))}, "
                           f"лингвистических признаков={len(analysis_result.get('linguistic_features', []))}")
            
            self.logger.info(f"Комплексный анализ завершен. Найдено герундиев: {len(analysis_result.get('gerunds', []))}")
            
            return {
                'completed': True,
                'success': True,
                'result': analysis_result,
                'prompt': prompt,
                'response': response
            }
            
        except Exception as e:
            self.logger.error(f"Ошибка при комплексном анализе: {e}")
            return {
                'completed': True,
                'success': False,
                'error': str(e)
            }
    
    def _create_comprehensive_analysis_prompt(self, text: str, entities: List[Dict], 
                                            actions: List[Dict], relations: List[Dict]) -> str:
        """
        Создает промпт для комплексного лингвистического анализа
        """
        # Загружаем базовый промпт из файла
        base_prompt = self._load_prompt_template('comprehensive_analysis_prompt.txt')
        
        if not base_prompt:
            raise FileNotFoundError(
                "Файл промпта 'comprehensive_analysis_prompt.txt' не найден в директории prompts/. "
                "Убедитесь, что файл существует и доступен для чтения."
            )
        
        # Формируем данные для подстановки
        entities_text = ""
        for entity in entities:
            entities_text += f"- {entity['id']}: {entity['text']} ({entity.get('category', 'unknown')})\n"
        
        actions_text = ""
        for action in actions:
            actions_text += f"- {action['id']}: {action['text']}\n"
        
        # Подставляем данные в промпт (без relations)
        prompt = base_prompt.format(
            text=text,
            entities=entities_text,
            actions=actions_text
        )
        
        return prompt
    
    def _parse_comprehensive_analysis_response(self, response: str, entities: List[Dict], 
                                             actions: List[Dict]) -> Dict:
        """
        Парсит ответ LLM для комплексного анализа
        """
        result = {
            'reasoning': [],
            'gerunds': [],
            'category_changes': [],
            'linguistic_features': []
        }
        
        data = self._parse_llm_json_response(response)
        if not data:
            return result
        
        # Обрабатываем reasoning
        if 'reasoning' in data:
            result['reasoning'] = data['reasoning']
        
        # Обрабатываем герундии
        if 'gerunds' in data:
            for gerund in data['gerunds']:
                entity_id = gerund.get('entity_id')
                gerund_text = gerund.get('text', '')
                
                # Проверяем, что entity_id существует
                if not entity_id or not any(e['id'] == entity_id for e in entities):
                    self.logger.warning(f"Неизвестный entity_id для герундия: {entity_id}")
                    continue
                
                # Находим соответствующую сущность
                entity = next((e for e in entities if e['id'] == entity_id), None)
                if not entity:
                    continue
                
                # Проверяем, что герундий реально присутствует в тексте сущности
                entity_text = entity.get('text', '').lower()
                if gerund_text.lower() not in entity_text:
                    self.logger.warning(f"Герундий '{gerund_text}' не найден в тексте сущности '{entity_text}'")
                    continue
                
                result['gerunds'].append(gerund)
        
        # Обрабатываем изменения категорий
        if 'category_changes' in data:
            for change in data['category_changes']:
                entity_id = change.get('entity_id')
                if entity_id and any(e['id'] == entity_id for e in entities):
                    result['category_changes'].append(change)
        
        # Обрабатываем лингвистические признаки (новый формат)
        if 'linguistic_features' in data:
            analyzed_actions = set()
            
            for feature in data['linguistic_features']:
                action_id = feature.get('action_id')
                action_text = feature.get('text', '')
                
                # Проверяем, что action_id существует
                if not action_id or not any(a['id'] == action_id for a in actions):
                    self.logger.warning(f"Неизвестный action_id для лингвистического признака: {action_id}")
                    continue
                
                # Валидируем модальность
                modality = feature.get('modality', '')
                valid_modalities = [
                    'none', 'obligation', 'ability', 'desire', 'readiness', 'intention',
                    'permission', 'necessity', 'possibility', 'impossibility',
                    'prohibition', 'advice', 'preference', 'habit', 'probability',
                    'certainty'
                ]
                if modality not in valid_modalities:
                    self.logger.warning(f"Неизвестное значение модальности: {modality}")
                    modality = 'none'  # Устанавливаем по умолчанию
                
                # Валидируем отрицание
                negation = feature.get('negation', {})
                if not isinstance(negation, dict):
                    negation = {'present': False, 'scope': None}
                else:
                    negation.setdefault('present', False)
                    negation.setdefault('scope', None)
                
                # Валидируем аспект
                aspect = feature.get('aspect', {})
                if not isinstance(aspect, dict):
                    aspect = {'type': 'none', 'description': None}
                else:
                    aspect_type = aspect.get('type', 'none')
                    valid_aspects = ['start', 'completion', 'continuation', 'none']
                    if aspect_type not in valid_aspects:
                        aspect_type = 'none'
                    aspect = {
                        'type': aspect_type,
                        'description': aspect.get('description', None)
                    }
                
                # Отслеживаем проанализированные действия
                analyzed_actions.add(action_id)
                
                # Добавляем валидированный признак
                validated_feature = {
                    'action_id': action_id,
                    'text': action_text,
                    'modality': modality,
                    'negation': negation,
                    'aspect': aspect,
                    'confidence': feature.get('confidence', 0.5)
                }
                
                result['linguistic_features'].append(validated_feature)
            
            # Проверяем полноту анализа - добавляем отсутствующие действия
            all_action_ids = {action['id'] for action in actions}
            missing_actions = all_action_ids - analyzed_actions
            if missing_actions:
                self.logger.warning(f"Лингвистические признаки не определены для действий: {missing_actions}")
                # Добавляем отсутствующие действия с дефолтными значениями
                for action_id in missing_actions:
                    action = next((a for a in actions if a['id'] == action_id), None)
                    if action:
                        result['linguistic_features'].append({
                            'action_id': action_id,
                            'text': action['text'],
                            'modality': 'none',
                            'negation': {'present': False, 'scope': None},
                            'aspect': {'type': 'none', 'description': None},
                            'confidence': 0.5
                        })
        
        return result
    
    def _entity_action_redistribution(self, text: str, entities: List[Dict], 
                                     actions: List[Dict], relations: List[Dict], 
                                     stage1_result: Dict) -> Dict:
        """
        Этап 2: Перераспределение сущностей и действий
        """
        self.logger.info("Выполняем перераспределение сущностей и действий...")
        
        # TODO: Реализовать логику перераспределения
        # Пока возвращаем заглушку
        return {
            'completed': True,
            'success': True,
            'result': {
                'message': 'Перераспределение будет реализовано в следующей итерации',
                'gerunds_moved': [],
                'categories_updated': []
            }
        }
    
    def _completeness_check(self, text: str, entities: List[Dict], 
                           actions: List[Dict], relations: List[Dict], 
                           validation_results: Dict) -> Dict:
        """
        Этап 3: Проверка полноты после перераспределения
        """
        self.logger.info("Выполняем проверку полноты...")
        
        # TODO: Реализовать проверку полноты
        return {
            'completed': True,
            'success': True,
            'result': {
                'message': 'Проверка полноты будет реализована в следующей итерации',
                'missing_entities': [],
                'missing_actions': [],
                'missing_relations': []
            }
        }
    
    def _relation_validation(self, text: str, entities: List[Dict], 
                           actions: List[Dict], relations: List[Dict], 
                           validation_results: Dict) -> Dict:
        """
        Этап 4: Валидация связей и ролей
        """
        self.logger.info("Выполняем валидацию связей...")
        
        # TODO: Реализовать валидацию связей
        return {
            'completed': True,
            'success': True,
            'result': {
                'message': 'Валидация связей будет реализована в следующей итерации',
                'role_corrections': [],
                'missing_participants': [],
                'semantic_issues': []
            }
        }
    
    def _generate_final_recommendations(self, validation_results: Dict) -> List[str]:
        """
        Генерирует финальные рекомендации на основе всех этапов валидации
        """
        recommendations = []
        
        # Анализируем результаты каждого этапа
        for stage_name, stage_result in validation_results['stages'].items():
            if stage_result.get('success') and stage_result.get('result'):
                result = stage_result['result']
                
                if 'gerunds' in result and result['gerunds']:
                    recommendations.append(f"Найдено {len(result['gerunds'])} герундиев для переклассификации")
                
                if 'category_changes' in result and result['category_changes']:
                    recommendations.append(f"Предложено {len(result['category_changes'])} изменений категорий")
                
                if 'linguistic_features' in result and result['linguistic_features']:
                    recommendations.append(f"Выявлено {len(result['linguistic_features'])} лингвистических признаков")
        
        if not recommendations:
            recommendations.append("Все этапы валидации прошли успешно, существенных изменений не требуется")
        
        return recommendations 
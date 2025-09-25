import re
import json
from typing import List, Dict, Set, Tuple, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.text_analyzer.model_manager import ModelManager
from src.text_analyzer.ellipsis import EllipsisProcessor
from src.text_analyzer.coreference import CoreferenceProcessor
from src.text_analyzer.entities import EntityExtractor
from src.text_analyzer.gerund_detector import GerundDetector
from src.text_analyzer.relations_analyzer import RelationsAnalyzer
from src.text_analyzer.llm_validation import LLMValidationAnalyzer
from src.utils.logger import setup_logger
from config import LOCAL_MODEL_CONFIG, FILE_PATHS, ACTION_DETECTION_CONFIG
from datetime import datetime

class TextAnalyzer:
    """Основной класс для анализа текста"""
    
    def __init__(self, data_path: str = 'data/', llama_server_url: Optional[str] = None):
        """Инициализация анализатора текста"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        # Инициализация кэша
        self.cache_file = FILE_PATHS["output_file"]
        
        # Инициализация ModelManager
        self.model_manager = ModelManager()
        
        # Инициализация подмодулей
        self.morph_analyzer = self.model_manager.get_morphological_analyzer(data_path)
        self.ellipsis_processor = EllipsisProcessor(llama_server_url)
        self.coreference_processor = CoreferenceProcessor(llama_server_url)
        self.entity_extractor = EntityExtractor(data_path)
        self.relations_analyzer = RelationsAnalyzer(data_path, llama_server_url)
        self.llm_validator = LLMValidationAnalyzer(data_path, llama_server_url)
        
        # Инициализация детектора отглагольных существительных (если включен в конфиге)
        if ACTION_DETECTION_CONFIG.get("use_suffix_check", True) == False:
            self.gerund_detector = GerundDetector(llama_server_url)
        else:
            self.gerund_detector = None
        
        # Результаты анализа
        self.original_text = ""
        self.processed_text = ""
        self.tokens_data = []
        self.lemmas = []
        self.pronouns = []
        self.verbs_list = set()
        self.has_dashes = False
        
    def analyze_text(self, text: str) -> Dict:
        """
        Основной метод анализа текста
        """
        self.logger.info("Начинаем анализ текста...")
        
        # Нормализация текста
        normalized_text = self._normalize_text(text)
        self.logger.debug(f"Нормализованный текст: {normalized_text}")
        
        # Проверяем наличие кэша
        if self.cache_file and os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    cached_result = json.load(f)
                
                # Проверяем, что кэшированный текст совпадает с нормализованным
                if cached_result.get('normalized_text') == normalized_text:
                    self.logger.info("Найден кэш предыдущего анализа")
                    return self._process_with_cache(cached_result, normalized_text)
                else:
                    self.logger.info("Кэш недействителен (текст изменился)")
            except Exception as e:
                self.logger.warning(f"Ошибка при загрузке кэша: {e}")
        
        # Выполняем полный анализ
        return self._process_full_analysis(text, normalized_text)
    
    def extract_entities_from_processed_text(self, text: str) -> Dict:
        """
        Извлечение сущностей из уже обработанного текста
        """
        return self.entity_extractor.extract_entities_from_processed_text(
            text, 
            gerund_detection_results=getattr(self, 'gerund_detection_results', {})
        )
    
    def _normalize_text(self, text: str) -> str:
        """
        Нормализация текста - удаление лишних пробелов и переносов строк
        """
        # Заменяем множественные переносы строк на одинарные пробелы
        text = re.sub(r'\n+', ' ', text)
        # Удаляем лишние пробелы
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _extract_nouns_from_text(self, text: str) -> List[str]:
        """
        Извлекает существительные из текста для детекции отглагольных существительных
        
        Args:
            text: Текст для анализа
            
        Returns:
            Список существительных в единственном числе, именительном падеже
        """
        if not text or not text.strip():
            return []
        
        nouns = []
        
        # Используем морфологический анализатор для извлечения существительных
        try:
            # Токенизация текста
            from razdel import sentenize, tokenize
            tokens = []
            for sent in sentenize(text):
                sent_tokens = [_.text for _ in tokenize(sent.text)]
                tokens.extend(sent_tokens)
            
            # Анализ каждого токена
            for token in tokens:
                # Пропускаем пунктуацию и короткие токены
                if not re.match(r'[а-яё]', token.lower()) or len(token) < 2:
                    continue
                
                # Анализируем токен с помощью pymorphy
                parsed = self.morph_analyzer.pymorph.parse(token)
                if parsed:
                    parse = parsed[0]  # берем первый разбор
                    pos = parse.tag.POS
                    
                    # Составляем список существительных
                    if pos in ['NOUN', 'PROPN']:
                        # Приводим к именительному падежу единственного числа
                        normalized = parse.inflect({'nomn', 'sing'})
                        if normalized:
                            nouns.append(normalized.word)
                        else:
                            nouns.append(parse.normal_form)
            
            # Убираем дубликаты и сортируем
            unique_nouns = list(set(nouns))
            unique_nouns.sort()
            
            self.logger.debug(f"Извлечено {len(unique_nouns)} уникальных существительных для детекции отглагольных")
            return unique_nouns
            
        except Exception as e:
            self.logger.warning(f"Ошибка при извлечении существительных: {e}")
            return []
    
    def _check_action_suffixes(self, noun: str) -> Optional[str]:
        """
        Проверяет, является ли существительное отглагольным по суффиксам
        
        Args:
            noun: Существительное для проверки
            
        Returns:
            Глагол-основа или None, если не является отглагольным
        """
        action_suffixes = ACTION_DETECTION_CONFIG["action_suffixes"]
        action_terms = ACTION_DETECTION_CONFIG["action_terms"]
        
        # Проверяем специальные термины
        if noun.lower() in action_terms:
            return noun.lower()
        
        # Проверяем суффиксы
        for suffix in action_suffixes:
            if noun.lower().endswith(suffix):
                # Пытаемся восстановить глагол-основу
                stem = noun.lower()[:-len(suffix)]
                if stem:
                    return stem
        
        return None
    
    def _process_with_cache(self, cached_result: Dict, normalized_text: str) -> Dict:
        """
        Обработка с использованием кэша
        """
        self.logger.info("Используем кэш для ускорения анализа")
        
        # Восстанавливаем базовую структуру результата
        result = {
            'original_text': cached_result.get('original_text', ''),
            'normalized_text': normalized_text,
            'processing_stages': cached_result.get('processing_stages', {}),
            'final_processed_text': '',
            'entities': [],
            'actions': [],
            'relations': {},
            'tokens_data': [],
            'summary': {'total_entities': 0, 'total_actions': 0, 'total_tokens': 0, 'total_relations': 0}
        }
        
        stages = cached_result.get('processing_stages', {})
        
        # Восстанавливаем состояние из кэша
        if 'step1_morphological' in stages and stages['step1_morphological'].get('success'):
            self.logger.info("=== Шаг 1: Используем кэш морфологического анализа ===")
            morph_result = stages['step1_morphological']['result']
            self.verbs_list = morph_result.get('verbs', [])
            self.pronouns = morph_result.get('pronouns', [])
            self.coreference_processor.set_pronouns(self.pronouns)
            result['processing_stages']['step1_morphological'] = stages['step1_morphological']
        else:
            self.logger.info("=== Шаг 1: Морфологический анализ (кэш недействителен) ===")
            try:
                morph_result = self.morph_analyzer.step1_pymorphy_analysis(normalized_text)
                self.verbs_list = self.morph_analyzer.get_verbs_list()
                self.pronouns = self.morph_analyzer.find_pronouns_with_slovnet(normalized_text)
                self.coreference_processor.set_pronouns(self.pronouns)
                
                result['processing_stages']['step1_morphological'] = {
                    'completed': True,
                    'success': True,
                    'result': morph_result
                }
                self._save_intermediate_result(result, 'step1_morphological')
            except Exception as e:
                raise RuntimeError(f"Ошибка в морфологическом анализе: {e}")
        
        # Шаг 2: Поиск тире
        step2_cache = stages.get('step2_dash_detection', {'success': False})
        if not step2_cache.get('success'):
            self.logger.info("=== Шаг 2: Поиск тире (кэш недействителен) ===")
            try:
                self.has_dashes = self.ellipsis_processor.step2_find_dashes(normalized_text)
                result['processing_stages']['step2_dash_detection'] = {
                    'completed': True,
                    'success': True,
                    'result': self.has_dashes
                }
                self._save_intermediate_result(result, 'step2_dash_detection')
            except Exception as e:
                raise RuntimeError(f"Ошибка в поиске тире: {e}")
        else:
            self.logger.info("=== Шаг 2: Используем кэш поиска тире ===")
            self.has_dashes = step2_cache['result']
            result['processing_stages']['step2_dash_detection'] = step2_cache
        
        # Шаг 3: Обработка кореференций
        step3_cache = stages.get('step3_coreference', {'success': False})
        if not step3_cache.get('success'):
            self.logger.info("=== Шаг 3: Обработка кореференций (кэш недействителен) ===")
            try:
                processed_text = self.coreference_processor.step3_process_coreference(normalized_text)
                result['processing_stages']['step3_coreference'] = {
                    'completed': True,
                    'success': True,
                    'input_text': normalized_text,
                    'output_text': processed_text,
                    'pronouns_found': len(self.pronouns)
                }
                self._save_intermediate_result(result, 'step3_coreference')
            except Exception as e:
                raise RuntimeError(f"Ошибка в обработке кореференций: {e}")
        else:
            self.logger.info("=== Шаг 3: Используем кэш кореференций ===")
            processed_text = step3_cache['output_text']
            result['processing_stages']['step3_coreference'] = step3_cache
        
        # Шаг 4: Обработка эллипсисов
        step4_cache = stages.get('step4_ellipsis', {'success': False})
        if not step4_cache.get('success'):
            self.logger.info("=== Шаг 4: Обработка эллипсисов (кэш недействителен) ===")
            try:
                text_before_ellipsis = processed_text
                processed_text, ellipsis_success, unauthorized_verbs = self.ellipsis_processor.step4_process_ellipsis(
                    processed_text, self.verbs_list
                )
                
                if not ellipsis_success:
                    raise RuntimeError(f"Обработка эллипсисов завершилась с ошибкой. Неразрешенные глаголы: {unauthorized_verbs}")
                
                result['processing_stages']['step4_ellipsis'] = {
                    'completed': True,
                    'success': ellipsis_success,
                    'input_text': text_before_ellipsis,
                    'output_text': processed_text,
                    'unauthorized_verbs': unauthorized_verbs
                }
                self._save_intermediate_result(result, 'step4_ellipsis')
            except Exception as e:
                raise RuntimeError(f"Ошибка в обработке эллипсисов: {e}")
        else:
            self.logger.info("=== Шаг 4: Используем кэш эллипсисов ===")
            processed_text = step4_cache['output_text']
            result['processing_stages']['step4_ellipsis'] = step4_cache
        
        # Шаг 4.5: Детекция отглагольных существительных (если включена)
        if self.gerund_detector is not None:
            self.logger.info("=== Шаг 4.5: Детекция отглагольных существительных ===")
            try:
                # Извлекаем все существительные из текста для анализа
                nouns_for_detection = self._extract_nouns_from_text(processed_text)
                
                if nouns_for_detection:
                    gerund_results = self.gerund_detector.detect_gerunds(nouns_for_detection)
                    
                    # Создаем словарь для быстрого поиска
                    gerund_dict = {}
                    for gerund_result in gerund_results:
                        if gerund_result['category'] == 'action':
                            gerund_dict[gerund_result['noun']] = {
                                'verb': gerund_result['verb'],
                                'confidence': gerund_result['confidence']
                            }
                    
                    result['processing_stages']['step4_5_gerund_detection'] = {
                        'completed': True,
                        'success': True,
                        'nouns_analyzed': len(nouns_for_detection),
                        'actions_found': len(gerund_dict),
                        'gerund_results': gerund_results
                    }
                    
                    # Сохраняем результаты для использования в следующих этапах
                    self.gerund_detection_results = gerund_dict
                    
                    self.logger.info(f"Проанализировано существительных: {len(nouns_for_detection)}")
                    self.logger.info(f"Найдено отглагольных существительных: {len(gerund_dict)}")
                else:
                    result['processing_stages']['step4_5_gerund_detection'] = {
                        'completed': True,
                        'success': True,
                        'nouns_analyzed': 0,
                        'actions_found': 0,
                        'gerund_results': []
                    }
                    self.gerund_detection_results = {}
                    
            except Exception as e:
                self.logger.error(f"Ошибка в детекции отглагольных существительных: {e}")
                result['processing_stages']['step4_5_gerund_detection'] = {
                    'completed': True,
                    'success': False,
                    'error': str(e)
                }
                self.gerund_detection_results = {}
        else:
            self.logger.info("=== Шаг 4.5: Детекция отглагольных существительных по суффиксам ===")
            
            # Извлекаем все существительные из текста для анализа
            nouns_for_detection = self._extract_nouns_from_text(processed_text)
            
            if nouns_for_detection:
                # Проверяем каждое существительное по суффиксам
                suffix_results = []
                actions_found = 0
                
                for noun in nouns_for_detection:
                    verb = self._check_action_suffixes(noun)
                    if verb:
                        suffix_results.append({
                            'noun': noun,
                            'verb': verb,
                            'confidence': 0.5,  # Низкая уверенность для суффиксного метода
                            'category': 'action'
                        })
                        actions_found += 1
                    else:
                        suffix_results.append({
                            'noun': noun,
                            'verb': 'нет',
                            'confidence': 0.0,
                            'category': 'нет'
                        })
                
                # Создаем словарь для быстрого поиска
                gerund_dict = {}
                for result in suffix_results:
                    if result['category'] == 'action':
                        gerund_dict[result['noun']] = {
                            'verb': result['verb'],
                            'confidence': result['confidence']
                        }
                
                result['processing_stages']['step4_5_gerund_detection'] = {
                    'completed': True,
                    'success': True,
                    'method': 'suffix_check',
                    'nouns_analyzed': len(nouns_for_detection),
                    'actions_found': actions_found,
                    'gerund_results': suffix_results
                }
                
                # Сохраняем результаты для использования в следующих этапах
                self.gerund_detection_results = gerund_dict
                
                self.logger.info(f"Проанализировано существительных: {len(nouns_for_detection)}")
                self.logger.info(f"Найдено отглагольных существительных по суффиксам: {actions_found}")
            else:
                result['processing_stages']['step4_5_gerund_detection'] = {
                    'completed': True,
                    'success': True,
                    'method': 'suffix_check',
                    'nouns_analyzed': 0,
                    'actions_found': 0,
                    'gerund_results': []
                }
                self.gerund_detection_results = {}
        
        self._save_intermediate_result(result, 'step4_5_gerund_detection')
        
        # Шаг 5: Извлечение сущностей
        step5_cache = stages.get('step5_entities', {'success': False})
        if not step5_cache.get('success'):
            self.logger.info("=== Шаг 5: Извлечение сущностей (кэш недействителен) ===")
            # Передаем результаты детекции отглагольных существительных
            entities_result = self.entity_extractor.step5_extract_entities(
                processed_text, 
                processed_entity_tokens=None, 
                gerund_detection_results=getattr(self, 'gerund_detection_results', {})
            )
            result['processing_stages']['step5_entities'] = {
                'completed': True,
                'success': True,
                'result': entities_result
            }
            result['entities'] = entities_result['entities']
            result['summary']['total_entities'] = entities_result['entity_count']
            self._save_intermediate_result(result, 'step5_entities')
        else:
            self.logger.info("=== Шаг 5: Используем кэш сущностей ===")
            entities_result = step5_cache['result']
            result['entities'] = entities_result['entities']
            result['summary']['total_entities'] = entities_result['entity_count']
            result['processing_stages']['step5_entities'] = step5_cache
        
        # Шаг 6: Извлечение действий
        step6_cache = stages.get('step6_actions', {'success': False})
        if not step6_cache.get('success'):
            self.logger.info("=== Шаг 6: Извлечение действий (кэш недействителен) ===")
            # Используем заполненный список токенов для исключения дублирования
            actions_result = self.entity_extractor.step5_extract_actions(processed_text, processed_entity_tokens)
            result['processing_stages']['step6_actions'] = {
                'completed': True,
                'success': True,
                'result': actions_result
            }
            result['actions'] = actions_result['actions']
            result['summary']['total_actions'] = actions_result['action_count']
            self._save_intermediate_result(result, 'step6_actions')
        else:
            self.logger.info("=== Шаг 6: Используем кэш действий ===")
            actions_result = step6_cache['result']
            result['processing_stages']['step6_actions'] = step6_cache
            result['actions'] = actions_result['actions']
            result['summary']['total_actions'] = actions_result['action_count']
        
        # Шаг 7: Анализ не назначенных токенов
        step7_cache = stages.get('step7_unassigned_tokens', {'success': False})
        if not step7_cache.get('success'):
            self.logger.info("=== Шаг 7: Анализ не назначенных токенов (кэш недействителен) ===")
            unassigned_result = self.entity_extractor.step7_analyze_unassigned_tokens(
                processed_text, entities_result['entities'], actions_result['actions']
            )
            result['processing_stages']['step7_unassigned_tokens'] = unassigned_result
            self._save_intermediate_result(result, 'step7_unassigned_tokens')
        else:
            self.logger.info("=== Шаг 7: Используем кэш анализа не назначенных токенов ===")
            result['processing_stages']['step7_unassigned_tokens'] = step7_cache
        
        # Шаг 8: Анализ отношений
        step8_cache = stages.get('step8_relations', {'success': False})
        if not step8_cache.get('success'):
            self.logger.info("=== Шаг 8: Анализ отношений (кэш недействителен) ===")
            relations_result = self.relations_analyzer.analyze_relations(
                processed_text, entities_result['entities'], actions_result['actions'],
                entities_result.get('syntax_data')
            )
            result['processing_stages']['step8_relations'] = {
                'completed': True,
                'success': True,
                'result': relations_result
            }
            result['relations'] = relations_result
            result['summary']['total_relations'] = relations_result['summary']['total_action_participants']
            self._save_intermediate_result(result, 'step8_relations')
        else:
            self.logger.info("=== Шаг 8: Используем кэш анализа отношений ===")
            relations_result = step8_cache['result']
            result['processing_stages']['step8_relations'] = step8_cache
            result['relations'] = relations_result
            result['summary']['total_relations'] = relations_result['summary']['total_action_participants']
        
        # Шаг 9: LLM валидация результатов
        self.logger.info("=== Шаг 9: LLM валидация результатов ===")
        validation_result = self.llm_validator.validate_analysis(
            processed_text,  # Используем обработанный текст после эллипсисов
            entities_result['entities'], 
            actions_result['actions'],
            relations_result.get('action_participants', []),
            entities_result.get('syntax_data')
        )
        
        result['processing_stages']['step9_llm_validation'] = {
            'completed': True,
            'success': True,
            'result': validation_result
        }
        self._save_intermediate_result(result, 'step9_llm_validation')
        
        # Сбор токенов с идентификаторами
        self.tokens_data = self.entity_extractor.collect_tokens_with_entity_ids(
            processed_text, entities_result['entities'], actions_result['actions']
        )
        
        result['final_processed_text'] = processed_text
        result['tokens_data'] = self.tokens_data
        result['summary']['total_tokens'] = len(self.tokens_data)
        
        self.logger.info("Анализ завершен с использованием кэша!")
        return result
    
    def _process_full_analysis(self, text: str, normalized_text: str) -> Dict:
        """
        Полный анализ без использования кэша
        """
        # Инициализируем базовый результат
        result = {
            'original_text': text,
            'normalized_text': normalized_text,
            'processing_stages': {},
            'final_processed_text': '',
            'entities': [],
            'actions': [],
            'relations': {},
            'tokens_data': [],
            'summary': {'total_entities': 0, 'total_actions': 0, 'total_tokens': 0, 'total_relations': 0}
        }
        
        try:
            # Шаг 1: Морфологический анализ
            self.logger.info("=== Шаг 1: Морфологический анализ ===")
            morph_result = self.morph_analyzer.step1_pymorphy_analysis(normalized_text)
            self.verbs_list = self.morph_analyzer.get_verbs_list()
            
            # Поиск местоимений
            self.pronouns = self.morph_analyzer.find_pronouns_with_slovnet(normalized_text)
            self.coreference_processor.set_pronouns(self.pronouns)
            
            self.logger.info(f"Найдено глаголов: {len(self.verbs_list)}")
            self.logger.info(f"Найдено местоимений: {len(self.pronouns)}")
            
            result['processing_stages']['step1_morphological'] = {
                'completed': True,
                'success': True,
                'result': morph_result
            }
            self._save_intermediate_result(result, 'step1_morphological')
            
            # Шаг 2: Поиск тире
            self.logger.info("=== Шаг 2: Поиск тире ===")
            self.has_dashes = self.ellipsis_processor.step2_find_dashes(normalized_text)
            self.logger.info(f"Найдено тире: {self.has_dashes}")
            
            result['processing_stages']['step2_dash_detection'] = {
                'completed': True,
                'success': True,
                'result': self.has_dashes
            }
            self._save_intermediate_result(result, 'step2_dash_detection')
            
            # Шаг 3: Обработка кореференций
            self.logger.info("=== Шаг 3: Обработка кореференций ===")
            processed_text = self.coreference_processor.step3_process_coreference(normalized_text)
            self.logger.debug(f"Текст после обработки кореференций: {processed_text}")
            
            result['processing_stages']['step3_coreference'] = {
                'completed': True,
                'success': True,
                'input_text': normalized_text,
                'output_text': processed_text,
                'pronouns_found': len(self.pronouns),
                'pronouns_details': self.pronouns
            }
            self._save_intermediate_result(result, 'step3_coreference')
            
            # Шаг 4: Обработка эллипсисов
            self.logger.info("=== Шаг 4: Обработка эллипсисов ===")
            text_before_ellipsis = processed_text
            processed_text, ellipsis_success, unauthorized_verbs = self.ellipsis_processor.step4_process_ellipsis(
                processed_text, self.verbs_list
            )
            
            if not ellipsis_success:
                raise RuntimeError(f"Обработка эллипсисов завершилась с ошибкой. Неразрешенные глаголы: {unauthorized_verbs}")
            
            self.logger.debug(f"Текст после обработки эллипсисов: {processed_text}")
            
            result['processing_stages']['step4_ellipsis'] = {
                'completed': True,
                'success': ellipsis_success,
                'input_text': text_before_ellipsis,
                'output_text': processed_text,
                'unauthorized_verbs': unauthorized_verbs
            }
            self._save_intermediate_result(result, 'step4_ellipsis')
            
            # Шаг 4.5: Детекция отглагольных существительных (если включена)
            if self.gerund_detector is not None:
                self.logger.info("=== Шаг 4.5: Детекция отглагольных существительных ===")
                try:
                    # Извлекаем все существительные из текста для анализа
                    nouns_for_detection = self._extract_nouns_from_text(processed_text)
                    
                    if nouns_for_detection:
                        gerund_results = self.gerund_detector.detect_gerunds(nouns_for_detection)
                        
                        # Создаем словарь для быстрого поиска
                        gerund_dict = {}
                        for gerund_result in gerund_results:
                            if gerund_result['category'] == 'action':
                                gerund_dict[gerund_result['noun']] = {
                                    'verb': gerund_result['verb'],
                                    'confidence': gerund_result['confidence']
                                }
                        
                        result['processing_stages']['step4_5_gerund_detection'] = {
                            'completed': True,
                            'success': True,
                            'nouns_analyzed': len(nouns_for_detection),
                            'actions_found': len(gerund_dict),
                            'gerund_results': gerund_results
                        }
                        
                        # Сохраняем результаты для использования в следующих этапах
                        self.gerund_detection_results = gerund_dict
                        
                        self.logger.info(f"Проанализировано существительных: {len(nouns_for_detection)}")
                        self.logger.info(f"Найдено отглагольных существительных: {len(gerund_dict)}")
                    else:
                        result['processing_stages']['step4_5_gerund_detection'] = {
                            'completed': True,
                            'success': True,
                            'nouns_analyzed': 0,
                            'actions_found': 0,
                            'gerund_results': []
                        }
                        self.gerund_detection_results = {}
                        
                except Exception as e:
                    self.logger.error(f"Ошибка в детекции отглагольных существительных: {e}")
                    result['processing_stages']['step4_5_gerund_detection'] = {
                        'completed': True,
                        'success': False,
                        'error': str(e)
                    }
                    self.gerund_detection_results = {}
            else:
                self.logger.info("=== Шаг 4.5: Детекция отглагольных существительных по суффиксам ===")
                
                # Извлекаем все существительные из текста для анализа
                nouns_for_detection = self._extract_nouns_from_text(processed_text)
                
                if nouns_for_detection:
                    # Проверяем каждое существительное по суффиксам
                    suffix_results = []
                    actions_found = 0
                    
                    for noun in nouns_for_detection:
                        verb = self._check_action_suffixes(noun)
                        if verb:
                            suffix_results.append({
                                'noun': noun,
                                'verb': verb,
                                'confidence': 0.5,  # Низкая уверенность для суффиксного метода
                                'category': 'action'
                            })
                            actions_found += 1
                        else:
                            suffix_results.append({
                                'noun': noun,
                                'verb': 'нет',
                                'confidence': 0.0,
                                'category': 'нет'
                            })
                    
                    # Создаем словарь для быстрого поиска
                    gerund_dict = {}
                    for result in suffix_results:
                        if result['category'] == 'action':
                            gerund_dict[result['noun']] = {
                                'verb': result['verb'],
                                'confidence': result['confidence']
                            }
                    
                    result['processing_stages']['step4_5_gerund_detection'] = {
                        'completed': True,
                        'success': True,
                        'method': 'suffix_check',
                        'nouns_analyzed': len(nouns_for_detection),
                        'actions_found': actions_found,
                        'gerund_results': suffix_results
                    }
                    
                    # Сохраняем результаты для использования в следующих этапах
                    self.gerund_detection_results = gerund_dict
                    
                    self.logger.info(f"Проанализировано существительных: {len(nouns_for_detection)}")
                    self.logger.info(f"Найдено отглагольных существительных по суффиксам: {actions_found}")
                else:
                    result['processing_stages']['step4_5_gerund_detection'] = {
                        'completed': True,
                        'success': True,
                        'method': 'suffix_check',
                        'nouns_analyzed': 0,
                        'actions_found': 0,
                        'gerund_results': []
                    }
                    self.gerund_detection_results = {}
            
            self._save_intermediate_result(result, 'step4_5_gerund_detection')
            
            # Шаг 5: Извлечение сущностей
            self.logger.info("=== Шаг 5: Извлечение сущностей ===")
            # Создаем пустой список токенов
            processed_entity_tokens = set()
            entities_result = self.entity_extractor.step5_extract_entities(
                processed_text, 
                processed_entity_tokens=None, 
                gerund_detection_results=getattr(self, 'gerund_detection_results', {})
            )
            
            if not entities_result or 'entities' not in entities_result:
                raise RuntimeError("Извлечение сущностей завершилось с ошибкой - не получен корректный результат")
            
            result['processing_stages']['step5_entities'] = {
                'completed': True,
                'success': True,
                'result': entities_result
            }
            result['entities'] = entities_result['entities']
            result['summary']['total_entities'] = entities_result['entity_count']
            self._save_intermediate_result(result, 'step5_entities')
            
            # Шаг 6: Извлечение действий
            self.logger.info("=== Шаг 6: Извлечение действий ===")
            # Используем заполненный список токенов для исключения дублирования
            actions_result = self.entity_extractor.step5_extract_actions(processed_text, processed_entity_tokens)
            
            if not actions_result or 'actions' not in actions_result:
                raise RuntimeError("Извлечение действий завершилось с ошибкой - не получен корректный результат")
            
            result['processing_stages']['step6_actions'] = {
                'completed': True,
                'success': True,
                'result': actions_result
            }
            result['actions'] = actions_result['actions']
            result['summary']['total_actions'] = actions_result['action_count']
            self._save_intermediate_result(result, 'step6_actions')
            
            # Шаг 7: Анализ не назначенных токенов
            self.logger.info("=== Шаг 7: Анализ не назначенных токенов ===")
            unassigned_result = self.entity_extractor.step7_analyze_unassigned_tokens(
                processed_text, entities_result['entities'], actions_result['actions']
            )
            
            if not unassigned_result:
                raise RuntimeError("Анализ не назначенных токенов завершился с ошибкой")
            
            result['processing_stages']['step7_unassigned_tokens'] = unassigned_result
            self._save_intermediate_result(result, 'step7_unassigned_tokens')
            
            # Шаг 8: Анализ отношений
            self.logger.info("=== Шаг 8: Анализ отношений ===")
            relations_result = self.relations_analyzer.analyze_relations(
                processed_text, entities_result['entities'], actions_result['actions'],
                entities_result.get('syntax_data')
            )
            
            if not relations_result:
                raise RuntimeError("Анализ отношений завершился с ошибкой - не получен корректный результат")
            
            result['processing_stages']['step8_relations'] = {
                'completed': True,
                'success': True,
                'result': relations_result
            }
            result['relations'] = relations_result
            result['summary']['total_relations'] = relations_result['summary']['total_action_participants']
            self._save_intermediate_result(result, 'step8_relations')
            
            # Шаг 9: LLM валидация результатов
            self.logger.info("=== Шаг 9: LLM валидация результатов ===")
            validation_result = self.llm_validator.validate_analysis(
                processed_text,  # Используем обработанный текст после эллипсисов
                entities_result['entities'], 
                actions_result['actions'],
                relations_result.get('action_participants', []),
                entities_result.get('syntax_data')
            )
            
            if not validation_result:
                raise RuntimeError("LLM валидация результатов завершилась с ошибкой")
            
            result['processing_stages']['step9_llm_validation'] = {
                'completed': True,
                'success': True,
                'result': validation_result
            }
            self._save_intermediate_result(result, 'step9_llm_validation')
            
            # Сбор токенов с идентификаторами
            self.tokens_data = self.entity_extractor.collect_tokens_with_entity_ids(
                processed_text, entities_result['entities'], actions_result['actions']
            )
            
            result['final_processed_text'] = processed_text
            result['tokens_data'] = self.tokens_data
            result['summary']['total_tokens'] = len(self.tokens_data)
            
            self.logger.info("Анализ завершен успешно!")
            self.logger.info(f"Найдено сущностей: {entities_result['entity_count']}")
            self.logger.info(f"Найдено действий: {actions_result['action_count']}")
            self.logger.info(f"Обработано токенов: {len(self.tokens_data)}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Критическая ошибка в процессе анализа: {e}")
            # Сохраняем информацию о том, на каком этапе произошла ошибка
            result['processing_stages']['error'] = {
                'completed': False,
                'success': False,
                'error_message': str(e),
                'error_type': type(e).__name__
            }
            self._save_intermediate_result(result, 'error')
            raise RuntimeError(f"Анализ текста прерван на этапе обработки: {e}")
    
    def _save_intermediate_result(self, result: Dict, stage_name: str):
        """
        Сохраняет промежуточный результат анализа
        """
        try:
            # Создаем папку если её нет
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            
            # Добавляем информацию о последнем сохраненном этапе
            result['last_saved_stage'] = stage_name
            result['last_saved_time'] = str(datetime.now())
            
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            
            self.logger.debug(f"Промежуточный результат сохранен после этапа: {stage_name}")
        except Exception as e:
            self.logger.warning(f"Не удалось сохранить промежуточный результат: {e}")
    
    def clear_cache(self):
        """Очищает кэш анализа"""
        if self.cache_file and os.path.exists(self.cache_file):
            try:
                os.remove(self.cache_file)
                self.logger.info("Кэш очищен")
            except Exception as e:
                self.logger.warning(f"Не удалось удалить кэш: {e}")
        else:
            self.logger.info("Кэш не найден") 
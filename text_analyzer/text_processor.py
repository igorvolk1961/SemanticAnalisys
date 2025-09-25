import re
from typing import Dict, List
from src.text_analyzer.token_extractor import TokenExtractor
from src.text_analyzer.ner_analyzer import NerAnalyzer
from src.text_analyzer.gerund_detector import GerundDetector
from src.text_analyzer.entity_classifier import EntityClassifier
from src.text_analyzer.entity_builder import EntityBuilder
from src.text_analyzer.action_builder import ActionBuilder
from src.text_analyzer.relation_builder import RelationBuilder
from src.text_analyzer.llm_relation_builder import LLMRelationBuilder
from src.text_analyzer.coreference import CoreferenceProcessor
from src.text_analyzer.ellipsis import EllipsisProcessor
from src.text_analyzer.integrated_morph_analyzer import IntegratedMorphAnalyzer
from src.text_analyzer.syntax_postprocessor import SyntaxPostprocessor
from src.utils.logger import setup_logger
from src.utils.cache import LLMCache


class TextProcessor:
    """Главный класс для обработки текста через все этапы"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация процессора текста"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        # Инициализация всех компонентов
        self.token_extractor = TokenExtractor(data_path)
        self.ner_analyzer = NerAnalyzer(data_path)
        self.gerund_detector = GerundDetector(data_path)
        self.entity_classifier = EntityClassifier(data_path)
        self.entity_builder = EntityBuilder(data_path)
        self.action_builder = ActionBuilder(data_path)
        self.relation_builder = RelationBuilder(data_path)
        self.llm_relation_builder = LLMRelationBuilder(data_path)
        
        # Создаём pymorphy2 только один раз
        import pymorphy2
        self.pymorph_analyzer = pymorphy2.MorphAnalyzer()
        
        # Инициализация интегрированного морфологического анализатора
        self.morph_analyzer = IntegratedMorphAnalyzer(data_path, self.pymorph_analyzer)
        
        # Инициализация процессоров кореференций и эллипсисов
        self.coreference_processor = CoreferenceProcessor()
        self.ellipsis_processor = EllipsisProcessor()
        
        # Инициализация постпроцессора синтаксиса
        self.syntax_postprocessor = SyntaxPostprocessor()
        
        # Инициализация кэша
        self.cache = LLMCache()
    
    def process_text(self, text: str, use_llm_relations: bool = False, use_zero_shot_classification: bool = False) -> Dict:
        """
        Обрабатывает текст через все этапы
        
        Args:
            text: Исходный текст
            use_llm_relations: Использовать ли LLM для расширенных отношений
            use_zero_shot_classification: Использовать ли zero-shot классификацию сущностей
            
        Returns:
            Dict с результатами всех этапов обработки
        """
        self.logger.info("=== Начало обработки текста ===")
        
        # ШАГ 0: Нормализация текста
        self.logger.info("ШАГ 0: Нормализация текста")
        try:
            normalized_text = self._normalize_text(text)
            self.logger.debug(f"Нормализованный текст: {normalized_text}")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при нормализации текста: {e}")
            raise RuntimeError(f"Неудача на этапе нормализации текста: {e}")
        
        # ШАГ 1: Извлечение токенов и предложений
        self.logger.info("ШАГ 1: Извлечение токенов и предложений")
        try:
            token_results = self.token_extractor.extract_tokens_and_sentences(normalized_text)
            tokens = token_results['tokens']
            sentences = token_results['sentences']
            if not tokens:
                raise RuntimeError("Не удалось извлечь токены из текста")
            self.logger.info(f"Извлечено токенов: {len(tokens)}")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при извлечении токенов: {e}")
            raise RuntimeError(f"Неудача на этапе извлечения токенов: {e}")
        
        # ШАГ 1.1: Постобработка синтаксического дерева
        self.logger.info("ШАГ 1.1: Постобработка синтаксического дерева")
        try:
            tokens = self.syntax_postprocessor.postprocess_syntax_tree(tokens)
            self.logger.info("Постобработка синтаксического дерева завершена")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при постобработке синтаксического дерева: {e}")
            raise RuntimeError(f"Неудача на этапе постобработки синтаксического дерева: {e}")
        
        # ШАГ 2: Интегрированный морфологический анализ (slovnet + pymorphy2)
        self.logger.info("ШАГ 2: Интегрированный морфологический анализ")
        try:
            # Используем интегрированный анализатор (slovnet + pymorphy2)
            self.logger.info("Выполняем интегрированный анализ с использованием slovnet и pymorphy2")
            morph_result = self.morph_analyzer.analyze_text(normalized_text)
            verbs_list = self.morph_analyzer.get_verbs_list()
            pronouns = self.morph_analyzer.get_pronouns()
            
            # Обогащаем токены интегрированной морфологической информацией
            self._enrich_tokens_with_integrated_morphology(tokens, morph_result)
            
            self.logger.info(f"Найдено глаголов: {len(verbs_list)}")
            self.logger.info(f"Найдено местоимений: {len(pronouns)}")
            self.logger.info(f"Проанализировано токенов: {len(morph_result['integrated_morph_data'])}")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при морфологическом анализе: {e}")
            raise RuntimeError(f"Неудача на этапе морфологического анализа: {e}")
        
        # ШАГ 3: Обработка кореференций
        self.logger.info("ШАГ 3: Обработка кореференций")
        processed_text = normalized_text
        try:
            # Используем местоимения, найденные в морфологическом анализе
            self.coreference_processor.set_pronouns(pronouns)
            
            if pronouns:
                processed_text = self.coreference_processor.step3_process_coreference(normalized_text)  # Используем нормализованный текст
                self.logger.debug(f"Текст после обработки кореференций: {processed_text}")
                self.logger.info(f"Обработано кореференций: {len(pronouns)}")
            else:
                self.logger.info("Местоимения не найдены, пропускаем обработку кореференций")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при обработке кореференций: {e}")
            raise RuntimeError(f"Неудача на этапе обработки кореференций: {e}")
        
        # ШАГ 4: Обработка эллипсисов
        self.logger.info("ШАГ 4: Обработка эллипсисов")
        has_dashes = False  # Инициализируем переменную
        try:
            # Поиск тире и обработка эллипсисов в одном этапе
            has_dashes = self.ellipsis_processor.step2_find_dashes(processed_text)
            
            if has_dashes:
                processed_text, ellipsis_success, unauthorized_verbs = self.ellipsis_processor.step4_process_ellipsis(
                    processed_text, verbs_list, tokens, normalized_text  # Используем результат кореференций, но кэшируем по нормализованному тексту
                )
                if ellipsis_success:
                    self.logger.debug(f"Текст после обработки эллипсисов: {processed_text}")
                    self.logger.info("Эллипсисы обработаны успешно")
                else:
                    raise RuntimeError(f"Неудачная обработка эллипсисов: {unauthorized_verbs}")
            else:
                self.logger.info("Тире не найдены, пропускаем обработку эллипсисов")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при обработке эллипсисов: {e}")
            raise RuntimeError(f"Неудача на этапе обработки эллипсисов: {e}")
        
        # ПРОВЕРКА: Повторный морфологический анализ после кореференций и эллипсисов
        if pronouns or has_dashes:
            self.logger.info("ШАГ 2.1: Повторный морфологический анализ после кореференций и эллипсисов")
            try:
                # Выполняем повторный морфологический анализ на обработанном тексте
                self.logger.info("Выполняем повторный интегрированный анализ на обработанном тексте")
                morph_result = self.morph_analyzer.analyze_text(processed_text)
                verbs_list = self.morph_analyzer.get_verbs_list()
                pronouns = self.morph_analyzer.get_pronouns()
                
                # Извлекаем новые токены из обработанного текста
                token_results = self.token_extractor.extract_tokens_and_sentences(processed_text)
                tokens = token_results['tokens']
                sentences = token_results['sentences']
                
                # Постобработка синтаксического дерева для новых токенов
                tokens = self.syntax_postprocessor.postprocess_syntax_tree(tokens)
                
                # Обогащаем новые токены интегрированной морфологической информацией
                self._enrich_tokens_with_integrated_morphology(tokens, morph_result)
                
                self.logger.info(f"Повторный анализ: найдено глаголов: {len(verbs_list)}")
                self.logger.info(f"Повторный анализ: найдено местоимений: {len(pronouns)}")
                self.logger.info(f"Повторный анализ: проанализировано токенов: {len(morph_result['integrated_morph_data'])}")
            except Exception as e:
                self.logger.error(f"Критическая ошибка при повторном морфологическом анализе: {e}")
                raise RuntimeError(f"Неудача на этапе повторного морфологического анализа: {e}")
        else:
            self.logger.info("Повторный морфологический анализ не требуется (нет местоимений и тире)")
        
        # ШАГ 5: NER анализ (на обработанном тексте)
        self.logger.info("ШАГ 5: NER анализ")
        try:
            ner_results = self.ner_analyzer.analyze_ner_for_tokens(tokens, sentences)
            self.logger.info(f"NER анализ завершен, найдено аннотаций: {len(ner_results['ner_annotations'])}")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при NER анализе: {e}")
            raise RuntimeError(f"Неудача на этапе NER анализа: {e}")
        
        # Сохранение состояния после шага 5
        self.logger.info("Сохранение состояния после шага 5 (NER анализ)")
        try:
            self._save_state_after_step5(tokens, sentences, ner_results, processed_text)
            self.logger.info("Состояние после шага 5 сохранено успешно")
        except Exception as e:
            self.logger.warning(f"Не удалось сохранить состояние после шага 5: {e}")
        
        # ШАГ 6: Детекция герундиев
        self.logger.info("ШАГ 6: Детекция герундиев")
        
        # Проверяем кэш для шага 6
        cached_gerund_result = self.cache.get_cached_result('gerund_detection', normalized_text)
        if cached_gerund_result:
            self.logger.info("Найден валидный кэш для детекции герундиев")
            gerund_results = cached_gerund_result
        else:
            try:
                gerund_results = self.gerund_detector.detect_gerunds(tokens)
                self.logger.info(f"Детекция герундиев завершена, найдено герундиев: {gerund_results['tokens_marked_as_gerunds']}")
                
                # Сохраняем результат в кэш
                self.cache.save_result('gerund_detection', normalized_text, gerund_results)
                
            except Exception as e:
                self.logger.error(f"Критическая ошибка при детекции герундиев: {e}")
                raise RuntimeError(f"Неудача на этапе детекции герундиев: {e}")
        
        # Сохранение состояния после шага 6
        self.logger.info("Сохранение состояния после шага 6 (детекция герундиев)")
        try:
            self._save_state_after_step6(tokens, sentences, gerund_results, processed_text)
            self.logger.info("Состояние после шага 6 сохранено успешно")
        except Exception as e:
            self.logger.warning(f"Не удалось сохранить состояние после шага 6: {e}")
        
        # ШАГ 7: Сборка сущностей
        self.logger.info("ШАГ 7: Сборка сущностей")
        try:
            entity_results = self.entity_builder.build_entities(tokens, sentences)
            self.logger.info(f"Сборка сущностей завершена, создано сущностей: {entity_results['entity_count']}")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при сборке сущностей: {e}")
            raise RuntimeError(f"Неудача на этапе сборки сущностей: {e}")
        
        # Сохранение состояния после шага 7
        self.logger.info("Сохранение состояния после шага 7 (сборка сущностей)")
        try:
            self._save_state_after_step7(tokens, sentences, entity_results, processed_text)
            self.logger.info("Состояние после шага 7 сохранено успешно")
        except Exception as e:
            self.logger.warning(f"Не удалось сохранить состояние после шага 7: {e}")
        
        # ШАГ 8: Сборка действий
        self.logger.info("ШАГ 8: Сборка действий")
        try:
            # Передаём полный processed_tokens из entity_builder
            processed_token_ids = set(entity_results.get('processed_tokens', []))
            action_results = self.action_builder.build_actions(tokens, sentences, processed_token_ids)
            self.logger.info(f"Сборка действий завершена, создано действий: {action_results['action_count']}")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при сборке действий: {e}")
            raise RuntimeError(f"Неудача на этапе сборки действий: {e}")
        
        # Сохранение состояния после шага 8
        self.logger.info("Сохранение состояния после шага 8 (сборка действий)")
        try:
            self._save_state_after_step8(tokens, sentences, entity_results, action_results, processed_text)
            self.logger.info("Состояние после шага 8 сохранено успешно")
        except Exception as e:
            self.logger.warning(f"Не удалось сохранить состояние после шага 8: {e}")
        
        # ПРОВЕРКА: Все ли токены использованы
        self.logger.info("ПРОВЕРКА: Проверка использования всех токенов")
        try:
            unused_tokens = self._check_unused_tokens(tokens, entity_results['entities'], action_results['actions'], entity_results.get('processed_tokens', []))
            if unused_tokens:
                # Сохраняем неиспользованные токены с их id и текстами в state_after_step8.json
                import json
                with open('logs/state_after_step8.json', encoding='utf-8') as f:
                    state = json.load(f)
                state['unused_tokens'] = [
                    {'id': tid, 'text': tokens[tid]['text']} for tid in unused_tokens
                ]
                with open('logs/state_after_step8.json', 'w', encoding='utf-8') as f:
                    json.dump(state, f, ensure_ascii=False, indent=2)
                error_msg = f"Найдены неиспользованные токены: {unused_tokens}"
                self.logger.error(error_msg)
                raise RuntimeError(error_msg)
            else:
                self.logger.info("Все токены успешно использованы")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при проверке токенов: {e}")
            raise RuntimeError(f"Неудача на этапе проверки токенов: {e}")
        
        # ШАГ 9: Построение базовых отношений
        self.logger.info("ШАГ 9: Построение базовых отношений")
        try:
            base_relation_results = self.relation_builder.build_relations(
                tokens, sentences, entity_results['entities'], action_results['actions']
            )
            self.logger.info(f"Построение базовых отношений завершено, создано отношений: {base_relation_results['relation_count']}")
        except Exception as e:
            self.logger.error(f"Критическая ошибка при построении базовых отношений: {e}")
            raise RuntimeError(f"Неудача на этапе построения базовых отношений: {e}")
        
        # ШАГ 10: Построение расширенных отношений (опционально)
        if use_llm_relations:
            self.logger.info("ШАГ 10: Построение расширенных отношений с LLM")
            try:
                relation_results = self.llm_relation_builder.build_extended_relations(
                    tokens, sentences, entity_results['entities'], 
                    action_results['actions'], base_relation_results['relations']
                )
                self.logger.info(f"Построение расширенных отношений завершено, добавлено отношений: {relation_results.get('extended_count', 0)}")
            except Exception as e:
                self.logger.error(f"Критическая ошибка при построении расширенных отношений: {e}")
                raise RuntimeError(f"Неудача на этапе построения расширенных отношений: {e}")
        else:
            relation_results = base_relation_results
        
        # ШАГ 11: Zero-shot классификация (опционально)
        classification_results = None
        if use_zero_shot_classification:
            self.logger.info("ШАГ 11: Zero-shot классификация сущностей")
            try:
                classification_results = self.entity_classifier.classify_entities(tokens)
                self.logger.info(f"Классификация завершена, классифицировано токенов: {classification_results['tokens_classified']}")
            except Exception as e:
                self.logger.error(f"Критическая ошибка при классификации сущностей: {e}")
                raise RuntimeError(f"Неудача на этапе классификации сущностей: {e}")
        else:
            self.logger.info("Zero-shot классификация пропущена (не включена)")
            classification_results = {'tokens_classified': 0}
        
        # Формируем итоговый результат
        final_results = {
            'original_text': text,
            'normalized_text': normalized_text,
            'processed_text': processed_text,
            'processing_steps': {
                'text_normalization': {'original_length': len(text), 'normalized_length': len(normalized_text)},
                'token_extraction': token_results,
                'morphological_analysis': {
                    'analyzer_used': 'integrated (slovnet + pymorphy2)',
                    'verbs_found': len(verbs_list), 
                    'pronouns_found': len(pronouns),
                    'repeated_analysis': pronouns or has_dashes
                },
                'coreference_processing': {'pronouns_found': len(pronouns)},
                'ellipsis_processing': {'has_dashes': has_dashes},
                'ner_analysis': ner_results,
                'gerund_detection': gerund_results,
                'entity_building': entity_results,
                'action_building': action_results,
                'base_relation_building': base_relation_results,
                'extended_relation_building': relation_results if use_llm_relations else None,
                'entity_classification': classification_results
            },
            'entities': entity_results['entities'],
            'actions': action_results['actions'],
            'relations': relation_results['relations'],
            'tokens': tokens,
            'sentences': sentences,
            'summary': {
                'token_count': token_results['token_count'],
                'sentence_count': token_results['sentence_count'],
                'entity_count': entity_results['entity_count'],
                'action_count': action_results['action_count'],
                'relation_count': relation_results['relation_count'],
                'ner_annotations_count': len(ner_results['ner_annotations']),
                'gerunds_detected': gerund_results['tokens_marked_as_gerunds'],
                'entities_classified': classification_results['tokens_classified'],
                'extended_relations_count': relation_results.get('extended_count', 0),
                'verbs_found': len(verbs_list),
                'pronouns_found': len(pronouns),
                'dashes_found': has_dashes,
                'morphological_analysis_repeated': pronouns or has_dashes,
                'zero_shot_classification_used': use_zero_shot_classification
            }
        }
        
        self.logger.info("=== Обработка текста завершена ===")
        self.logger.info(f"Итоговая статистика: {final_results['summary']}")
        
        return final_results
    

    
    def _check_unused_tokens(self, tokens: Dict, entities: List[Dict], actions: List[Dict], processed_tokens: List[str] = None) -> List[str]:
        """
        Проверяет, все ли токены использованы в сущностях или действиях
        """
        # Собираем все использованные токены (в числовом формате)
        used_token_ids = set()
        for entity in entities:
            for tid in entity.get('token_ids', []):
                used_token_ids.add(int(tid.split('_')[1]) if isinstance(tid, str) and '_' in tid else int(tid))
        for action in actions:
            for tid in action.get('token_ids', []):
                used_token_ids.add(int(tid.split('_')[1]) if isinstance(tid, str) and '_' in tid else int(tid))
        
        # Добавляем токены из processed_tokens (обработанные в EntityBuilder)
        if processed_tokens:
            for tid in processed_tokens:
                used_token_ids.add(int(tid.split('_')[1]) if isinstance(tid, str) and '_' in tid else int(tid))
        # Находим неиспользованные токены
        unused_token_ids = []
        allowed_unused_pos = {'PUNCT', 'SCONJ', 'CCONJ', 'PART'}  # Разрешенные неиспользованные части речи (как в старом коде)
        for token_id, token_data in tokens.items():
            tid_int = int(token_id.split('_')[1]) if isinstance(token_id, str) and '_' in token_id else int(token_id)
            if tid_int not in used_token_ids:
                # Проверяем, является ли токен разрешенным для неиспользования
                pos = token_data.get('morph', {}).get('pos', 'UNKNOWN')
                if pos not in allowed_unused_pos:
                    unused_token_ids.append(token_id)
                    self.logger.warning(f"Неиспользованный токен: {token_data['text']} (pos: {pos}, id: {token_id})")
        if unused_token_ids:
            self.logger.warning(f"Найдено {len(unused_token_ids)} неиспользованных токенов")
            # Выводим детальную информацию о неиспользованных токенах
            for token_id in unused_token_ids[:10]:  # Показываем первые 10
                token_data = tokens[token_id]
                self.logger.warning(f"  - {token_data['text']} (pos: {token_data.get('morph', {}).get('pos', 'UNKNOWN')}, sentence: {token_data.get('sentence_id', 'unknown')})")
            if len(unused_token_ids) > 10:
                self.logger.warning(f"  ... и еще {len(unused_token_ids) - 10} токенов")
        return unused_token_ids
    
    def get_processing_statistics(self, results: Dict) -> Dict:
        """
        Возвращает подробную статистику обработки
        
        Args:
            results: Результаты обработки текста
            
        Returns:
            Dict с подробной статистикой
        """
        stats = {
            'text_length': len(results['original_text']),
            'processed_text_length': len(results['processed_text']),
            'tokens': {
                'total': results['summary']['token_count'],
                'with_ner': results['processing_steps']['ner_analysis']['tokens_with_ner'],
                'gerunds': results['summary']['gerunds_detected'],
                'classified': results['summary']['entities_classified']
            },
            'entities': {
                'total': results['summary']['entity_count'],
                'by_source': {}
            },
            'actions': {
                'total': results['summary']['action_count'],
                'by_category': {}
            },
            'relations': {
                'total': results['summary']['relation_count'],
                'by_type': {},
                'by_source': {}
            },
            'preprocessing': {
                'pronouns_found': results['summary']['pronouns_found'],
                'dashes_found': results['summary']['dashes_found'],
                'text_modified': results['original_text'] != results['processed_text']
            }
        }
        
        # Статистика сущностей по источникам
        for entity in results['entities']:
            source = entity.get('source', 'unknown')
            if source not in stats['entities']['by_source']:
                stats['entities']['by_source'][source] = 0
            stats['entities']['by_source'][source] += 1
        
        # Статистика действий по категориям
        for action in results['actions']:
            category = action.get('category', 'unknown')
            if category not in stats['actions']['by_category']:
                stats['actions']['by_category'][category] = 0
            stats['actions']['by_category'][category] += 1
        
        # Статистика отношений по типам и источникам
        for relation in results['relations']:
            relation_type = relation.get('relation_type', 'unknown')
            source = relation.get('source', 'unknown')
            
            if relation_type not in stats['relations']['by_type']:
                stats['relations']['by_type'][relation_type] = 0
            stats['relations']['by_type'][relation_type] += 1
            
            if source not in stats['relations']['by_source']:
                stats['relations']['by_source'][source] = 0
            stats['relations']['by_source'][source] += 1
        
        return stats
    
    def _normalize_text(self, text: str) -> str:
        """
        Нормализация текста - удаление лишних пробелов и переносов строк
        
        Args:
            text: Исходный текст
            
        Returns:
            Нормализованный текст
        """
        # Заменяем множественные переносы строк на одинарные пробелы
        text = re.sub(r'\n+', ' ', text)
        # Удаляем лишние пробелы
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def _validate_normalization(self, original_text: str, normalized_text: str) -> Dict:
        """
        Валидация результатов нормализации текста
        
        Args:
            original_text: Исходный текст
            normalized_text: Нормализованный текст
            
        Returns:
            Словарь с результатами валидации
        """
        validation = {
            'is_valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Проверяем, что текст не стал пустым
        if not normalized_text.strip():
            validation['is_valid'] = False
            validation['errors'].append("Нормализованный текст пустой")
        
        # Проверяем, что не потеряли слишком много символов
        if len(normalized_text) < len(original_text) * 0.5:
            validation['warnings'].append("Возможно, потеряно слишком много символов при нормализации")
        
        # Проверяем, что не осталось множественных пробелов
        if re.search(r'\s{2,}', normalized_text):
            validation['warnings'].append("В нормализованном тексте остались множественные пробелы")
        
        return validation
    
    def _enrich_tokens_with_integrated_morphology(self, tokens: Dict, morph_result: Dict):
        """
        Обогащает токены интегрированной морфологической информацией
        
        Args:
            tokens: Словарь токенов
            morph_result: Результаты интегрированного морфологического анализа
        """
        try:
            # Создаем словарь интегрированных данных для быстрого поиска
            integrated_data = {item['token']: item for item in morph_result.get('integrated_morph_data', [])}
            
            # Проходим по всем токенам и добавляем интегрированную морфологическую информацию
            for token_id, token_data in tokens.items():
                token_text = token_data.get('text', '')
                integrated_item = integrated_data.get(token_text)
                
                if integrated_item:
                    # Добавляем интегрированную морфологическую информацию к токену
                    token_data['morph'] = {
                        'pos': integrated_item['pos'],  # POS от slovnet (контекстный)
                        'lemma': integrated_item['lemma'],  # Лемма от pymorphy2 (выбранная по контексту)
                        'slovnet_features': integrated_item['slovnet_features'],
                        'pymorphy_features': integrated_item['pymorphy_features']
                    }
                else:
                    # Если интегрированная информация не найдена, добавляем базовую
                    token_data['morph'] = {
                        'pos': 'UNKNOWN',
                        'lemma': token_text.lower(),
                        'slovnet_features': {},
                        'pymorphy_features': {}
                    }
            
            self.logger.debug(f"Обогащено интегрированной морфологической информацией {len(tokens)} токенов")
            
        except Exception as e:
            self.logger.warning(f"Ошибка при обогащении токенов интегрированной морфологической информацией: {e}")
            # В случае ошибки добавляем базовую морфологическую информацию
            for token_id, token_data in tokens.items():
                if 'morph' not in token_data:
                    token_data['morph'] = {
                        'pos': 'UNKNOWN',
                        'lemma': token_data.get('text', '').lower(),
                        'slovnet_features': {},
                        'pymorphy_features': {}
                    } 
    
    def _save_state_after_step5(self, tokens: Dict, sentences: List[Dict], ner_results: Dict, processed_text: str):
        """
        Сохраняет состояние после шага 5 (NER анализ) в файл
        
        Args:
            tokens: Словарь токенов
            sentences: Список предложений
            ner_results: Результаты NER анализа
            processed_text: Обработанный текст
        """
        import json
        import os
        from datetime import datetime
        
        # Создаем папку logs, если её нет
        os.makedirs('logs', exist_ok=True)
        
        # Формируем имя файла
        filename = f"logs/state_after_step5.json"
        
        # Подготавливаем данные для сохранения
        state_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'step': 'step_5_ner_analysis',
            'processed_text': processed_text,
            'tokens': tokens,
            'sentences': sentences,
            'ner_results': ner_results,
            'summary': {
                'token_count': len(tokens),
                'sentence_count': len(sentences),
                'ner_annotations_count': len(ner_results.get('ner_annotations', [])),
                'tokens_with_ner': ner_results.get('tokens_with_ner', 0),
                'ner_entities_found': len(ner_results.get('ner_entities', []))
            }
        }
        
        # Сохраняем в файл
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(state_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Состояние после шага 5 сохранено в файл: {filename}")
        
        # Также сохраняем краткую сводку в отдельный файл
        summary_filename = f"logs/step_05_summary.txt"
        with open(summary_filename, 'w', encoding='utf-8') as f:
            f.write(f"=== СОСТОЯНИЕ ПОСЛЕ ШАГА 5 (NER АНАЛИЗ) ===\n")
            f.write(f"Время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Обработанный текст: {len(processed_text)} символов\n")
            f.write(f"Токенов: {len(tokens)}\n")
            f.write(f"Предложений: {len(sentences)}\n")
            f.write(f"NER аннотаций: {len(ner_results.get('ner_annotations', []))}\n")
            f.write(f"Токенов с NER: {ner_results.get('tokens_with_ner', 0)}\n")
            f.write(f"NER сущностей: {len(ner_results.get('ner_entities', []))}\n\n")
            
            # Список NER сущностей
            f.write("=== NER СУЩНОСТИ ===\n")
            for entity in ner_results.get('ner_entities', []):
                f.write(f"- {entity.get('text', 'N/A')} ({entity.get('type', 'N/A')})\n")
            
            # Статистика по частям речи
            f.write("\n=== СТАТИСТИКА ПО ЧАСТЯМ РЕЧИ ===\n")
            pos_stats = {}
            for token_data in tokens.values():
                pos = token_data.get('morph', {}).get('pos', 'UNKNOWN')
                pos_stats[pos] = pos_stats.get(pos, 0) + 1
            
            for pos, count in sorted(pos_stats.items()):
                f.write(f"{pos}: {count}\n")
        
        self.logger.info(f"Краткая сводка сохранена в файл: {summary_filename}")
    
    def _save_state_after_step6(self, tokens: Dict, sentences: List[Dict], gerund_results: Dict, processed_text: str):
        """
        Сохраняет состояние после шага 6 (детекция герундиев) в файл
        
        Args:
            tokens: Словарь токенов
            sentences: Список предложений
            gerund_results: Результаты детекции герундиев
            processed_text: Обработанный текст
        """
        import json
        import os
        from datetime import datetime
        
        # Создаем папку logs, если её нет
        os.makedirs('logs', exist_ok=True)
        
        # Формируем имя файла
        filename = f"logs/state_after_step6.json"
        
        # Подготавливаем данные для сохранения
        state_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'step': 'step_6_gerund_detection',
            'processed_text': processed_text,
            'tokens': tokens,
            'sentences': sentences,
            'gerund_results': gerund_results,
            'summary': {
                'token_count': len(tokens),
                'sentence_count': len(sentences),
                'tokens_marked_as_gerunds': gerund_results.get('tokens_marked_as_gerunds', 0),
                'gerund_detection_method': gerund_results.get('detection_method', 'unknown')
            }
        }
        
        # Сохраняем в файл
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(state_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Состояние после шага 6 сохранено в файл: {filename}")
        
        # Также сохраняем краткую сводку в отдельный файл
        summary_filename = f"logs/step_06_summary.txt"
        with open(summary_filename, 'w', encoding='utf-8') as f:
            f.write(f"=== СОСТОЯНИЕ ПОСЛЕ ШАГА 6 (ДЕТЕКЦИЯ ГЕРУНДИЕВ) ===\n")
            f.write(f"Время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Обработанный текст: {len(processed_text)} символов\n")
            f.write(f"Токенов: {len(tokens)}\n")
            f.write(f"Предложений: {len(sentences)}\n")
            f.write(f"Токенов помечено как герундии: {gerund_results.get('tokens_marked_as_gerunds', 0)}\n")
            f.write(f"Метод детекции: {gerund_results.get('detection_method', 'unknown')}\n\n")
            
            # Список герундиев
            f.write("=== НАЙДЕННЫЕ ГЕРУНДИИ ===\n")
            gerund_tokens = [token_id for token_id, token_data in tokens.items() 
                           if token_data.get('is_gerund', False)]
            for token_id in gerund_tokens:
                token_data = tokens[token_id]
                f.write(f"- {token_data['text']} (ID: {token_id})\n")
        
        self.logger.info(f"Краткая сводка сохранена в файл: {summary_filename}")
    
    def _save_state_after_step7(self, tokens: Dict, sentences: List[Dict], entity_results: Dict, processed_text: str):
        """
        Сохраняет состояние после шага 7 (сборка сущностей) в файл
        
        Args:
            tokens: Словарь токенов
            sentences: Список предложений
            entity_results: Результаты сборки сущностей
            processed_text: Обработанный текст
        """
        import json
        import os
        from datetime import datetime
        
        # Создаем папку logs, если её нет
        os.makedirs('logs', exist_ok=True)
        
        # Формируем имя файла
        filename = f"logs/state_after_step7.json"
        
        # Подготавливаем данные для сохранения
        state_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'step': 'step_7_entity_building',
            'processed_text': processed_text,
            'tokens': tokens,
            'sentences': sentences,
            'entity_results': entity_results,
            'summary': {
                'token_count': len(tokens),
                'sentence_count': len(sentences),
                'entity_count': entity_results.get('entity_count', 0),
                'entities_by_source': entity_results.get('entities_by_source', {})
            }
        }
        
        # Сохраняем в файл
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(state_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Состояние после шага 7 сохранено в файл: {filename}")
        
        # Также сохраняем краткую сводку в отдельный файл
        summary_filename = f"logs/step_07_summary.txt"
        with open(summary_filename, 'w', encoding='utf-8') as f:
            f.write(f"=== СОСТОЯНИЕ ПОСЛЕ ШАГА 7 (СБОРКА СУЩНОСТЕЙ) ===\n")
            f.write(f"Время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Обработанный текст: {len(processed_text)} символов\n")
            f.write(f"Токенов: {len(tokens)}\n")
            f.write(f"Предложений: {len(sentences)}\n")
            f.write(f"Создано сущностей: {entity_results.get('entity_count', 0)}\n\n")
            
            # Список сущностей
            f.write("=== СОЗДАННЫЕ СУЩНОСТИ ===\n")
            for entity in entity_results.get('entities', []):
                f.write(f"- {entity.get('text', 'N/A')} (тип: {entity.get('type', 'N/A')}, источник: {entity.get('source', 'N/A')})\n")
        
        self.logger.info(f"Краткая сводка сохранена в файл: {summary_filename}")
    
    def _save_state_after_step8(self, tokens: Dict, sentences: List[Dict], entity_results: Dict, action_results: Dict, processed_text: str):
        """
        Сохраняет состояние после шага 8 (сборка действий) в файл
        
        Args:
            tokens: Словарь токенов
            sentences: Список предложений
            entity_results: Результаты сборки сущностей
            action_results: Результаты сборки действий
            processed_text: Обработанный текст
        """
        import json
        import os
        from datetime import datetime
        
        # Создаем папку logs, если её нет
        os.makedirs('logs', exist_ok=True)
        
        # Формируем имя файла
        filename = f"logs/state_after_step8.json"
        
        # Подготавливаем данные для сохранения
        state_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'step': 'step_8_action_building',
            'processed_text': processed_text,
            'tokens': tokens,
            'sentences': sentences,
            'entity_results': entity_results,
            'action_results': action_results,
            'summary': {
                'token_count': len(tokens),
                'sentence_count': len(sentences),
                'entity_count': entity_results.get('entity_count', 0),
                'action_count': action_results.get('action_count', 0),
                'actions_by_category': action_results.get('actions_by_category', {})
            }
        }
        
        # Сохраняем в файл
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(state_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Состояние после шага 8 сохранено в файл: {filename}")
        
        # Также сохраняем краткую сводку в отдельный файл
        summary_filename = f"logs/step_08_summary.txt"
        with open(summary_filename, 'w', encoding='utf-8') as f:
            f.write(f"=== СОСТОЯНИЕ ПОСЛЕ ШАГА 8 (СБОРКА ДЕЙСТВИЙ) ===\n")
            f.write(f"Время: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Обработанный текст: {len(processed_text)} символов\n")
            f.write(f"Токенов: {len(tokens)}\n")
            f.write(f"Предложений: {len(sentences)}\n")
            f.write(f"Создано сущностей: {entity_results.get('entity_count', 0)}\n")
            f.write(f"Создано действий: {action_results.get('action_count', 0)}\n\n")
            
            # Список действий
            f.write("=== СОЗДАННЫЕ ДЕЙСТВИЯ ===\n")
            for action in action_results.get('actions', []):
                f.write(f"- {action.get('text', 'N/A')} (категория: {action.get('category', 'N/A')})\n")
        
        self.logger.info(f"Краткая сводка сохранена в файл: {summary_filename}")
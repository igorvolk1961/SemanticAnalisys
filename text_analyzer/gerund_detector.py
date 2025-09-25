#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Модуль для поиска отглагольных существительных с использованием LLM
"""

import json
import logging
from typing import List, Dict, Optional
from pathlib import Path
import statistics
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import ACTION_DETECTION_CONFIG
from src.utils.logger import setup_logger
from src.backends.ollama_client import OllamaClient


class GerundDetector:
    """
    Класс для поиска отглагольных существительных среди существительных с использованием LLM
    """
    
    def __init__(self, data_path: str = 'data/'):
        """
        Инициализация детектора отглагольных существительных
        
        Args:
            data_path: Путь к данным
        """
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        # Ленивая инициализация LLM клиента
        self.llm_client = None
        self._llm_initialized = False
        
        # Параметры из конфига
        self.num_iterations = ACTION_DETECTION_CONFIG["num_iterations"]
        self.max_attempts_per_iteration = ACTION_DETECTION_CONFIG["max_attempts_per_iteration"]
        self.confidence_threshold = ACTION_DETECTION_CONFIG["confidence_threshold"]
        
        # Загружаем промпт
        prompt_path = Path(__file__).parent.parent.parent / "prompts" / "gerund_detection_prompt.txt"
        with open(prompt_path, 'r', encoding='utf-8') as f:
            self.prompt_template = f.read()
    
    def _initialize_llm_client(self):
        """Ленивая инициализация LLM клиента при необходимости"""
        if not self._llm_initialized and not ACTION_DETECTION_CONFIG.get('use_suffix_check', True):
            try:
                self.llm_client = OllamaClient(
                    base_url=ACTION_DETECTION_CONFIG.get('llama_server_url', 'http://localhost:8985')
                )
                self._llm_initialized = True
                self.logger.info("LLM клиент для детекции герундиев инициализирован")
            except Exception as e:
                self.logger.error(f"Не удалось инициализировать LLM клиент: {e}")
                raise RuntimeError(f"Критическая ошибка: не удалось инициализировать LLM клиент для детекции герундиев: {e}")
        elif ACTION_DETECTION_CONFIG.get('use_suffix_check', True):
            self.logger.info("Используется детекция герундиев по суффиксам")
    
    def detect_gerunds(self, tokens: Dict) -> Dict:
        """
        Определяет герундии среди токенов-существительных без NER категории
        
        Args:
            tokens: Словарь токенов
            
        Returns:
            Dict с результатами детекции герундиев
        """
        self.logger.info("=== Детекция герундиев ===")
        
        # Инициализируем LLM клиент при необходимости
        self._initialize_llm_client()
        
        gerund_results = {
            'tokens_marked_as_gerunds': 0,
            'gerund_tokens': [],
            'detection_method': 'suffix' if ACTION_DETECTION_CONFIG.get('use_suffix_check', True) else 'llm'
        }
        
        # Фильтруем токены-существительные без NER категории
        noun_tokens = []
        for token_id, token_data in tokens.items():
            if (token_data.get('morph', {}).get('pos') == 'NOUN' and 
                not token_data.get('ner_category')):
                noun_tokens.append((token_id, token_data))
        
        self.logger.debug(f"Найдено существительных без NER: {len(noun_tokens)}")
        
        if ACTION_DETECTION_CONFIG.get('use_suffix_check', True):
            # Используем проверку по суффиксам
            gerund_results.update(self._detect_gerunds_by_suffixes(noun_tokens))
        else:
            # Используем LLM
            gerund_results.update(self._detect_gerunds_by_llm(noun_tokens))
        
        self.logger.info(f"Детекция герундиев завершена. Помечено токенов: {gerund_results['tokens_marked_as_gerunds']}")
        
        return gerund_results
    
    def _detect_gerunds_by_suffixes(self, noun_tokens: List[tuple]) -> Dict:
        """
        Определяет герундии по суффиксам
        
        Args:
            noun_tokens: Список кортежей (token_id, token_data)
            
        Returns:
            Dict с результатами
        """
        self.logger.debug("Используем детекцию герундиев по суффиксам")
        
        gerund_tokens = []
        tokens_marked = 0
        
        # Получаем суффиксы из конфигурации
        action_suffixes = ACTION_DETECTION_CONFIG.get("action_suffixes", [])
        
        for token_id, token_data in noun_tokens:
            # Используем лемму для проверки суффиксов
            lemma = token_data.get('morph', {}).get('lemma', token_data['text'].lower())
            token_text = token_data['text'].lower()
            
            # Проверяем суффиксы в лемме
            is_gerund = False
            for suffix in action_suffixes:
                if lemma.endswith(suffix):
                    is_gerund = True
                    break
            
            # Проверяем специальные термины
            if not is_gerund:
                action_terms = ACTION_DETECTION_CONFIG.get("action_terms", [])
                if token_text in action_terms:
                    is_gerund = True
            
            if is_gerund:
                # Помечаем токен как герундий
                token_data['is_gerund'] = True
                token_data['gerund_confidence'] = 1.0  # Для метода suffix всегда 1.0
                token_data['gerund_source'] = 'suffix'
                # Для метода suffix НЕ добавляем gerund_verb
                
                gerund_tokens.append({
                    'token_id': token_id,
                    'text': token_data['text'],
                    'confidence': 1.0,  # Для метода suffix всегда 1.0
                    'method': 'suffix'
                })
                
                tokens_marked += 1
                self.logger.debug(f"Герундий по суффиксу: '{token_data['text']}'")
        
        return {
            'tokens_marked_as_gerunds': tokens_marked,
            'gerund_tokens': gerund_tokens
        }
    
    def _detect_gerunds_by_llm(self, noun_tokens: List[tuple]) -> Dict:
        """
        Определяет герундии с помощью LLM
        
        Args:
            noun_tokens: Список кортежей (token_id, token_data)
            
        Returns:
            Dict с результатами
        """
        self.logger.debug("Используем детекцию герундиев с помощью LLM")
        
        if not self.llm_client:
            self.logger.warning("LLM клиент недоступен, используем суффиксы")
            return self._detect_gerunds_by_suffixes(noun_tokens)
        
        gerund_tokens = []
        tokens_marked = 0
        
        # Группируем токены для batch обработки
        batch_size = 10
        for i in range(0, len(noun_tokens), batch_size):
            batch = noun_tokens[i:i + batch_size]
            
            try:
                # Формируем промпт для LLM
                words = [token_data['text'] for _, token_data in batch]
                prompt = self._create_gerund_detection_prompt(words)
                
                # Получаем ответ от LLM
                response = self.llm_client.generate(prompt)
                
                # Парсим ответ
                results = self._parse_llm_gerund_response(response, batch)
                
                # Применяем результаты
                for (token_id, token_data), result in zip(batch, results):
                    if result['is_gerund']:
                        token_data['is_gerund'] = True
                        token_data['gerund_confidence'] = result['confidence']
                        token_data['gerund_source'] = 'llm'
                        token_data['gerund_verb'] = result['verb']
                        
                        gerund_tokens.append({
                            'token_id': token_id,
                            'text': token_data['text'],
                            'gerund_verb': result['verb'],
                            'confidence': result['confidence'],
                            'method': 'llm'
                        })
                        
                        tokens_marked += 1
                        self.logger.debug(f"Герундий по LLM: '{token_data['text']}' -> '{result['verb']}' (confidence: {result['confidence']})")
                
            except RuntimeError as e:
                # Ошибки подключения - сразу выбрасываем исключение
                if "подключиться" in str(e) or "таймаут" in str(e):
                    self.logger.error(f"Критическая ошибка подключения при детекции герундиев: {e}")
                    raise RuntimeError(f"Не удалось выполнить детекцию герундиев - ошибка подключения: {e}")
                else:
                    # Другие ошибки - логируем и используем fallback
                    self.logger.warning(f"Ошибка LLM при детекции герундиев: {e}")
                    # Fallback к суффиксам для этого batch
                    fallback_results = self._detect_gerunds_by_suffixes(batch)
                    tokens_marked += fallback_results['tokens_marked_as_gerunds']
                    gerund_tokens.extend(fallback_results['gerund_tokens'])
            except Exception as e:
                self.logger.warning(f"Неожиданная ошибка при LLM детекции герундиев: {e}")
                # Fallback к суффиксам для этого batch
                fallback_results = self._detect_gerunds_by_suffixes(batch)
                tokens_marked += fallback_results['tokens_marked_as_gerunds']
                gerund_tokens.extend(fallback_results['gerund_tokens'])
        
        return {
            'tokens_marked_as_gerunds': tokens_marked,
            'gerund_tokens': gerund_tokens
        }
    
    def _create_gerund_detection_prompt(self, words: List[str]) -> str:
        """
        Создает промпт для детекции герундиев
        
        Args:
            words: Список слов для анализа
            
        Returns:
            Промпт для LLM
        """
        prompt = f"""Определи, какие из следующих существительных являются отглагольными (герундиями):

Слова: {', '.join(words)}

Для каждого слова ответь в формате JSON:
{{
    "word": "слово",
    "is_gerund": true/false,
    "verb": "исходный_глагол" (если is_gerund=true, иначе null),
    "confidence": 0.0-1.0
}}

Примеры отглагольных существительных:
- создание -> создавать
- выполнение -> выполнять
- управление -> управлять
- модернизация -> модернизировать

Ответь только JSON массивом объектов."""
        
        return prompt
    
    def _parse_llm_gerund_response(self, response: str, batch: List[tuple]) -> List[Dict]:
        """
        Парсит ответ LLM для детекции герундиев
        
        Args:
            response: Ответ от LLM
            batch: Исходный batch токенов
            
        Returns:
            Список результатов
        """
        results = []
        
        try:
            # Пытаемся извлечь JSON из ответа
            import json
            import re
            
            # Ищем JSON в ответе
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                parsed_results = json.loads(json_str)
                
                for result in parsed_results:
                    results.append({
                        'is_gerund': result.get('is_gerund', False),
                        'verb': result.get('verb', ''),
                        'confidence': result.get('confidence', 0.5)
                    })
            else:
                # Fallback: создаем пустые результаты
                for _ in batch:
                    results.append({
                        'is_gerund': False,
                        'verb': '',
                        'confidence': 0.0
                    })
        
        except Exception as e:
            self.logger.warning(f"Ошибка при парсинге LLM ответа: {e}")
            # Fallback: создаем пустые результаты
            for _ in batch:
                results.append({
                    'is_gerund': False,
                    'verb': '',
                    'confidence': 0.0
                })
        
        return results
    

    
    def detect_gerunds_with_llm(self, nouns: List[str]) -> List[Dict[str, str]]:
        """
        Находит отглагольные существительные среди списка существительных
        с многократным тестированием и усреднением результатов
        
        Args:
            nouns: Список существительных в единственном числе, именительном падеже
            
        Returns:
            Список пар {noun: существительное, verb: глагол_или_нет, confidence: средняя_уверенность, category: action_или_нет}
        """
        if not nouns:
            return []
        
        self.logger.info(f"Поиск отглагольных существительных среди {len(nouns)} существительных")
        self.logger.info(f"Количество итераций: {self.num_iterations}, попыток на итерацию: {self.max_attempts_per_iteration}, порог уверенности: {self.confidence_threshold}")
        
        # Выполняем многократное тестирование
        all_results = []
        failed_iterations = 0
        
        for iteration in range(self.num_iterations):
            self.logger.info(f"Итерация {iteration + 1}/{self.num_iterations}")
            
            try:
                iteration_result = self._single_iteration(nouns)
                
                # Проверяем, что итерация завершилась успешно
                if len(iteration_result) == len(nouns):
                    all_results.append(iteration_result)
                else:
                    self.logger.error(f"Итерация {iteration + 1} завершилась с ошибкой - неполный результат")
                    failed_iterations += 1
                    # Добавляем результат по умолчанию для этой итерации
                    all_results.append(self._create_default_result(nouns))
                    
            except Exception as e:
                self.logger.error(f"Критическая ошибка в итерации {iteration + 1}: {e}")
                # При критической ошибке немедленно прекращаем выполнение
                raise RuntimeError(f"Критическая ошибка в итерации {iteration + 1}: {e}")
        
        # Логируем статистику
        successful_iterations = self.num_iterations - failed_iterations
        self.logger.info(f"Успешных итераций: {successful_iterations}/{self.num_iterations}")
        
        if failed_iterations > 0:
            self.logger.warning(f"Критическое предупреждение: {failed_iterations} итераций завершились с ошибками")
        
        # Проверяем, есть ли хотя бы одна успешная итерация
        if successful_iterations == 0:
            self.logger.error("Все итерации завершились с ошибками")
            raise RuntimeError("Не удалось выполнить ни одной успешной итерации детекции отглагольных существительных")
        
        # Усредняем результаты
        final_results = self._average_results(all_results, nouns)
        
        # Определяем категорию на основе порогового значения
        for result in final_results:
            if result['confidence'] >= self.confidence_threshold and result['verb'] != 'нет':
                result['category'] = 'action'
            else:
                result['category'] = 'нет'
        
        gerunds_found = len([r for r in final_results if r['category'] == 'action'])
        self.logger.info(f"Найдено {gerunds_found} отглагольных существительных с порогом {self.confidence_threshold}")
        
        return final_results
    
    def _single_iteration(self, nouns: List[str]) -> List[Dict[str, str]]:
        """
        Выполняет одну итерацию поиска отглагольных существительных
        с множественными попытками получения синтаксически верного ответа
        
        Args:
            nouns: Список существительных
            
        Returns:
            Результаты одной итерации
        """
        # Формируем список существительных для промпта
        nouns_text = "\n".join([f"- {noun}" for noun in nouns])
        
        # Создаем промпт
        prompt = self.prompt_template.replace("{nouns}", nouns_text)
        
        # Пытаемся получить синтаксически верный ответ
        for attempt in range(self.max_attempts_per_iteration):
            self.logger.debug(f"Попытка {attempt + 1}/{self.max_attempts_per_iteration} получения ответа")
            
            try:
                # Отправляем запрос к LLM
                self.logger.debug(f"Отправляем запрос к LLM (длина промпта: {len(prompt)})")
                response = self.llm_client.generate_response(prompt)
                
                # Сохраняем сырой ответ для отладки
                self._last_raw_response = response
                
                if not response:
                    self.logger.warning(f"Получен пустой ответ от LLM (попытка {attempt + 1})")
                    continue
                
                self.logger.debug(f"Получен ответ от LLM (длина: {len(response)})")
                
                # Парсим JSON ответ
                result = self._parse_llm_response(response)
                if not result:
                    self.logger.warning(f"Не удалось распарсить JSON (попытка {attempt + 1})")
                    continue
                
                # Валидируем результат
                validated_result = self._validate_result(result, nouns)
                
                # Проверяем, что результат содержит все необходимые существительные
                if len(validated_result) == len(nouns):
                    self.logger.info(f"Успешно получен синтаксически верный ответ (попытка {attempt + 1})")
                    return validated_result
                else:
                    self.logger.warning(f"Результат содержит не все существительные: {len(validated_result)}/{len(nouns)} (попытка {attempt + 1})")
                    continue
                    
            except Exception as e:
                self.logger.error(f"Ошибка при попытке {attempt + 1}: {e}")
                continue
        
        # Если все попытки не удались, выбрасываем исключение
        self.logger.error(f"Не удалось получить синтаксически верный ответ после {self.max_attempts_per_iteration} попыток")
        raise RuntimeError(f"Не удалось получить синтаксически верный ответ от LLM после {self.max_attempts_per_iteration} попыток")
    
    def _average_results(self, all_results: List[List[Dict]], nouns: List[str]) -> List[Dict[str, str]]:
        """
        Усредняет результаты всех итераций
        
        Args:
            all_results: Список результатов всех итераций (все должны быть успешными)
            nouns: Исходный список существительных
            
        Returns:
            Усредненные результаты
        """
        averaged_results = []
        
        for i, noun in enumerate(nouns):
            noun_clean = noun.strip()
            
            # Собираем все результаты для этого существительного
            noun_results = []
            for iteration_results in all_results:
                if i < len(iteration_results):
                    noun_results.append(iteration_results[i])
            
            # Проверяем, что у нас есть результаты от всех итераций
            if len(noun_results) != len(all_results):
                self.logger.error(f"Неполные результаты для существительного '{noun_clean}': {len(noun_results)}/{len(all_results)}")
                raise RuntimeError(f"Неполные результаты для существительного '{noun_clean}'")
            
            # Анализируем глаголы
            verbs = [r['verb'] for r in noun_results if r['verb'] != 'нет']
            confidences = [r['confidence'] for r in noun_results]
            
            # Определяем итоговый глагол (наиболее частый)
            if verbs:
                # Если есть глаголы, берем самый частый
                verb_counts = {}
                for verb in verbs:
                    verb_counts[verb] = verb_counts.get(verb, 0) + 1
                
                most_common_verb = max(verb_counts.items(), key=lambda x: x[1])[0]
                final_verb = most_common_verb
            else:
                final_verb = 'нет'
            
            # Вычисляем среднюю уверенность
            avg_confidence = statistics.mean(confidences) if confidences else 0.0
            
            averaged_results.append({
                'noun': noun_clean,
                'verb': final_verb,
                'confidence': avg_confidence,
                'category': 'action' if avg_confidence >= self.confidence_threshold and final_verb != 'нет' else 'нет'
            })
        
        return averaged_results
    
    def _parse_llm_response(self, response: str) -> Optional[Dict]:
        """
        Парсит JSON ответ от LLM
        
        Args:
            response: Ответ от LLM
            
        Returns:
            Распарсенный JSON или None при ошибке
        """
        try:
            # Ищем JSON в ответе
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx == -1 or end_idx == 0:
                self.logger.warning("JSON не найден в ответе LLM")
                return None
            
            json_str = response[start_idx:end_idx]
            data = json.loads(json_str)
            
            return data
            
        except json.JSONDecodeError as e:
            self.logger.error(f"Ошибка парсинга JSON: {e}")
            return None
        except Exception as e:
            self.logger.error(f"Ошибка при парсинге ответа: {e}")
            return None
    
    def _validate_result(self, result: Dict, original_nouns: List[str]) -> List[Dict[str, str]]:
        """
        Валидирует результат от LLM
        
        Args:
            result: Результат от LLM
            original_nouns: Исходный список существительных
            
        Returns:
            Валидированный список пар
        """
        validated_pairs = []
        
        # Получаем пары из результата
        gerund_pairs = result.get('gerund_pairs', [])
        
        # Создаем словарь для быстрого поиска
        pairs_dict = {}
        for pair in gerund_pairs:
            noun = pair.get('noun', '').strip()
            verb = pair.get('verb', '').strip()
            confidence = pair.get('confidence', 0.5)
            if noun:
                pairs_dict[noun] = {'verb': verb, 'confidence': confidence}
        
        # Проверяем каждое исходное существительное
        for noun in original_nouns:
            noun_clean = noun.strip()
            pair_data = pairs_dict.get(noun_clean, {'verb': 'нет', 'confidence': 0.0})
            verb = pair_data['verb']
            confidence = pair_data['confidence']
            
            # Валидируем глагол по нашим правилам
            if verb != 'нет':
                # Проверяем, что глагол оканчивается на "ть"
                if not verb.endswith('ть'):
                    self.logger.warning(f"Глагол '{verb}' не оканчивается на 'ть' для существительного '{noun_clean}'")
                    verb = 'нет'
                    confidence = 0.0
                else:
                    # Проверяем, что первые 3 буквы глагола есть в существительном
                    verb_start = verb[:3].lower()
                    noun_lower = noun_clean.lower()
                    if verb_start not in noun_lower:
                        self.logger.warning(f"Первые 3 буквы глагола '{verb_start}' не найдены в существительном '{noun_clean}'")
                        verb = 'нет'
                        confidence = 0.0
            
            validated_pairs.append({
                'noun': noun_clean,
                'verb': verb,
                'confidence': confidence
            })
        
        return validated_pairs
    
    def _create_default_result(self, nouns: List[str]) -> List[Dict[str, str]]:
        """
        Создает результат по умолчанию (все "нет")
        
        Args:
            nouns: Список существительных
            
        Returns:
            Список пар с "нет" для всех существительных
        """
        return [{'noun': noun.strip(), 'verb': 'нет', 'confidence': 0.0} for noun in nouns] 
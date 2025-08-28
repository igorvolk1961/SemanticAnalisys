"""
LLM Batch Processor для Document Processing Pipeline
"""

from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import yaml
import asyncio
from time import perf_counter
from loguru import logger
import re
import json
import sys

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from backends.base import create_backend
from models import BackendConfig


class LLMBatchProcessor:
    """Пакетный процессор для LLM обработки"""
    _instances = {}  # Словарь для хранения экземпляров синглтонов
    
    def __new__(cls, backend_config: BackendConfig, app_config: Dict[str, Any]):
        # Создаем ключ на основе конфигурации
        config_key = f"{cls.__name__}_{hash(str(backend_config.dict()))}_{hash(str(app_config))}"

        if config_key not in cls._instances:
            instance = super(LLMBatchProcessor, cls).__new__(cls)
            cls._instances[config_key] = instance
            logger.info(f"✅ Создан новый экземпляр LLMBatchProcessor (синглтон)")
        else:
            logger.info(f"♻️ Используется существующий экземпляр LLMBatchProcessor (синглтон)")

        return cls._instances[config_key]
    
    def __init__(self, backend_config: BackendConfig, app_config: Dict[str, Any]):
        # Проверяем, не инициализирован ли уже этот экземпляр
        if hasattr(self, '_initialized') and self._initialized:
            logger.info(f"♻️ Экземпляр LLMBatchProcessor уже инициализирован, пропускаем повторную инициализацию")
            return

        logger.info(f"🚀 Начинаем инициализацию LLMBatchProcessor")
        self.backend_config = backend_config
        self.app_config = app_config
        self.backend = None  # Ленивая инициализация - бэкенд создастся как синглтон
        self.stats = {
            'total_time': 0,
            'total_input_tokens': 0,
            'total_output_tokens': 0,
            'max_input_tokens': 0,
            'max_output_tokens': 0,
            'max_total_tokens': 0,
            'num_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'success_rate': 0.0,
            'errors': {},
            'retries': 0,
            'max_retries': 0
        }
        
        # Загружаем шаблон промпта
        prompt_file_name = app_config.get('prompt_path', 'prompts/prompt_get_topics.json5')
        try:
            with open(prompt_file_name, 'r', encoding='utf-8') as f:
                self.user_prompt_template = f.read()
        except Exception as e:
            raise ValueError(f"Ошибка загрузки промпта: {e}")
        
        # Загружаем примеры
        examples = self.load_examples(app_config)
        self.user_prompt_template = self.user_prompt_template.replace("{examples}", examples)
        
        # Отмечаем, что экземпляр инициализирован
        self._initialized = True
        logger.info(f"✅ LLMBatchProcessor инициализирован")
    
    def load_examples(self, app_config: Dict[str, Any]) -> str:
        """Загрузка примеров из конфигурации"""
        examples_path = app_config.get('examples_path', 'config/examples_empty.yaml')
        
        try:
            with open(examples_path, 'r', encoding='utf-8') as f:
                examples_config = yaml.safe_load(f)
        except Exception as e:
            logger.warning(f"Не удалось загрузить примеры: {e}")
            return ""
        
        examples_text = []
        
        # Обрабатываем positive_cases
        if 'positive_cases' in examples_config and examples_config['positive_cases']:
            examples_text.append("ПОЛОЖИТЕЛЬНЫЕ ПРИМЕРЫ:")
            for i, example in enumerate(examples_config['positive_cases'], 1):
                text = Path(example['text']).read_text(encoding='utf-8').strip()
                json_p = Path(example['json_p']).read_text(encoding='utf-8').strip()
                
                examples_text.append(f"ПРИМЕР {i} ")
                examples_text.append(f"ТЕКСТ:{text}")
                examples_text.append(f"ОЖИДАЕМЫЙ JSON:{json_p}")
        
        # Обрабатываем negative_cases
        if 'negative_cases' in examples_config and examples_config['negative_cases']:
            examples_text.append("ОТРИЦАТЕЛЬНЫЕ ПРИМЕРЫ:")
            for i, example in enumerate(examples_config['negative_cases'], 1):
                text = Path(example['text']).read_text(encoding='utf-8').strip()
                json_p = Path(example['json_p']).read_text(encoding='utf-8').strip()
                json_n = Path(example['json_n']).read_text(encoding='utf-8').strip()
                
                examples_text.append(f"ПРИМЕР {i}")
                examples_text.append(f"ТЕКСТ:{text}")
                examples_text.append(f"НЕПРАВИЛЬНЫЙ JSON:{json_n}")
                examples_text.append(f"ОЖИДАЕМЫЙ JSON:{json_p}")
        
        return "".join(examples_text)
    
    async def _process_response(self, raw_response: Dict, prompt: str) -> Tuple[Dict, Optional[str], Optional[List[str]]]:
        """Обработка одного ответа путем извлечения и парсинга JSON контента"""
        try:
            # Извлекаем контент из choices[0].message.content
            content = raw_response.get("choices", [{}])[0].get("message", {}).get("content")
            if not content:
                raise ValueError("Контент не найден в ответе")
            
            # Пытаемся найти JSON в контенте
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if not json_match:
                raise ValueError("JSON структура не найдена в контенте")
            
            json_str = json_match.group()
            parsed = json.loads(json_str)
            
            # Если дошли сюда, ответ валиден
            return parsed, None, None
            
        except (json.JSONDecodeError, ValueError) as e:
            error_msg = str(e)
            return {
                "error": error_msg,
                "raw_response": content if 'content' in locals() else str(raw_response)
            }, error_msg, None
    
    async def process_batch(self, user_prompts: List[str]) -> List[Dict]:
        """Обработка пакета промптов"""
        if not self.backend:
            self.backend = create_backend(self.backend_config)
        
        start_time = perf_counter()
        
        # Обрабатываем пакет
        prompts = [self._build_prompt(text) for text in user_prompts]
        raw_responses = await self.backend.generate(prompts)
        
        # Обрабатываем ответы и повторяем неудачные
        max_retries = self.app_config.get('max_retries', 3)
        results = []
        failed_indices = []
        previous_results = [None] * len(user_prompts)
        correction_errors = [None] * len(user_prompts)
        
        # Первый проход - обрабатываем все ответы
        for i, raw_response in enumerate(raw_responses):
            result, error, errors = await self._process_response(raw_response, prompts[i])
            results.append(result)
            if error:
                logger.error(f"Ошибка обработки ответа для промпта {i}: {error}")
                failed_indices.append(i)
                if errors:
                    correction_errors[i] = errors
        
        # Второй проход - повторяем неудачные промпты
        for i in failed_indices:
            attempts = 0
            while attempts < max_retries:
                attempts += 1
                
                # Строим промпт с предыдущим результатом и ошибками
                prompt = self._build_prompt(
                    user_prompts[i],
                    previous_results[i],
                    correction_errors[i]
                )
                
                # Получаем ответ от бэкенда для неудачного промпта
                retry_response = await self.backend.generate([prompt])
                if not retry_response or not retry_response[0].get("success"):
                    logger.error(f"Не удалось получить ответ от бэкенда для промпта {i} (попытка {attempts}/{max_retries})")
                    if attempts == max_retries:
                        break
                    continue
                
                result, error, errors = await self._process_response(retry_response[0], prompts[i])
                if not error:
                    results[i] = result
                    break
                
                # Сохраняем результат и ошибки для следующей попытки
                previous_results[i] = result
                if errors:
                    if correction_errors[i] is None:
                        correction_errors[i] = []
                    correction_errors[i].extend(errors)
                
                logger.error(f"Ошибка обработки повторного ответа для промпта {i} (попытка {attempts}/{max_retries}): {error}")
                if attempts == max_retries:
                    results[i] = result
            
            # Обновляем статистику повторов
            self.stats['retries'] += attempts
            self.stats['max_retries'] = max(self.stats['max_retries'], attempts)
        
        # Обновляем статистику
        end_time = perf_counter()
        self.stats['total_time'] = end_time - start_time
        self.stats['num_requests'] = len(user_prompts)
        
        # Сбрасываем счетчики успеха/ошибок
        self.stats['successful_requests'] = 0
        self.stats['failed_requests'] = 0
        self.stats['errors'] = {}
        
        # Собираем статистику токенов и успешности из метрик и ответов
        if hasattr(self.backend, 'request_metrics'):
            for (request_id, metrics), response in zip(self.backend.request_metrics.items(), results):
                input_tokens = metrics.get('input_tokens', 0)
                output_tokens = metrics.get('output_tokens', 0)
                total_tokens = input_tokens + output_tokens
                
                self.stats['total_input_tokens'] += input_tokens
                self.stats['total_output_tokens'] += output_tokens
                self.stats['max_input_tokens'] = max(self.stats['max_input_tokens'], input_tokens)
                self.stats['max_output_tokens'] = max(self.stats['max_output_tokens'], output_tokens)
                self.stats['max_total_tokens'] = max(self.stats['max_total_tokens'], total_tokens)
                
                # Проверяем статус успеха из ответа
                if not response.get('error'):
                    self.stats['successful_requests'] += 1
                else:
                    self.stats['failed_requests'] += 1
                    error_msg = response.get('error', 'Неизвестная ошибка')
                    self.stats['errors'][error_msg] = self.stats['errors'].get(error_msg, 0) + 1
        
        # Вычисляем процент успеха
        self.stats['success_rate'] = self.stats['successful_requests'] / self.stats['num_requests'] if self.stats['num_requests'] > 0 else 0.0
        
        # Логируем статистику
        logger.info(f"Статистика пакетной обработки:")
        logger.info(f"Общее время: {self.stats['total_time']:.2f} секунд")
        logger.info(f"Количество запросов: {self.stats['num_requests']}")
        logger.info(f"Успешных запросов: {self.stats['successful_requests']}")
        logger.info(f"Неудачных запросов: {self.stats['failed_requests']}")
        logger.info(f"Процент успеха: {self.stats['success_rate']:.2%}")
        logger.info(f"Общее количество повторов: {self.stats['retries']}")
        logger.info(f"Максимум повторов на запрос: {self.stats['max_retries']}")
        if self.stats['errors']:
            logger.info("Ошибки:")
            for error, count in self.stats['errors'].items():
                logger.info(f"  - {error}: {count} раз")
        logger.info(f"Общее количество входных токенов: {self.stats['total_input_tokens']}")
        logger.info(f"Общее количество выходных токенов: {self.stats['total_output_tokens']}")
        logger.info(f"Максимум входных токенов: {self.stats['max_input_tokens']}")
        logger.info(f"Максимум выходных токенов: {self.stats['max_output_tokens']}")
        logger.info(f"Максимум общих токенов: {self.stats['max_total_tokens']}")
        
        return results
    
    def _build_prompt(self, text: str, previous_result: Optional[Dict] = None, correction_errors: Optional[List[str]] = None) -> str:
        """Построение промпта с опциональным предыдущим результатом и ошибками коррекции"""
        prompt = self.user_prompt_template.replace("{text}", text)
        
        # Проверяем, есть ли в шаблоне плейсхолдер previous_result
        if "{previous_result}" in prompt:
            if previous_result is None:
                # Для JSON промптов используем null, для текстовых - пустую строку
                if prompt.strip().startswith("{"):
                    previous_result_str = "null"
                else:
                    previous_result_str = ""
            else:
                previous_result_str = json.dumps(previous_result, ensure_ascii=False, indent=2)
            
            prompt = prompt.replace("{previous_result}", previous_result_str)
        
        return prompt

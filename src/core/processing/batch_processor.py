from typing import List, Dict, Any
from ..backends import create_backend
from ..config.model_config import ModelConfig
from ..config.app_config import AppConfig
from pathlib import Path
import yaml
import asyncio
from time import perf_counter
from loguru import logger


class BatchProcessor:
    def __init__(self, model_config: ModelConfig, app_config: AppConfig):
        self.model_config = model_config
        self.app_config = app_config
        self.backend = None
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
            'errors': {}
        }
        prompt_file_name = app_config.paths.prompt
        try:
            with open(prompt_file_name, 'r', encoding='utf-8') as f_user_prompt_template:
                self.user_prompt_template = f_user_prompt_template.read()
        except Exception as e:
            raise ValueError(f"Error loading user_prompt: {e}")

        examples = self.load_examples(app_config)
        self.user_prompt_template = self.user_prompt_template.replace("{examples}", examples)


    def load_examples(self, app_config: AppConfig):
        # Загружаем YAML-файл с примерами
        yaml_path = app_config.paths.examples
        with open(yaml_path, 'r', encoding='utf-8') as f:
            examples_config = yaml.safe_load(f)
        
        examples_text = []
        
        # Обрабатываем positive_cases
        if ('positive_cases' in examples_config) and \
           examples_config['positive_cases'] :
            examples_text.append("ПОЛОЖИТЕЛЬНЫЕ ПРИМЕРЫ:")
            for i, example in enumerate(examples_config['positive_cases'], 1):
                text = Path(example['text']).read_text(encoding='utf-8').strip()
                json_p = Path(example['json_p']).read_text(encoding='utf-8').strip()
                
                examples_text.append(f"\nПРИМЕР {i} \n")
                examples_text.append(f"\nТЕКСТ:\n{text}\n")
                examples_text.append(f"\nОЖИДАЕМЫЙ JSON:\n{json_p}\n\n")
        
        # Обрабатываем negative_cases
        if ('negative_cases' in examples_config) and \
           examples_config['negative_cases']:
            examples_text.append("\nОТРИЦАТЕЛЬНЫЕ ПРИМЕРЫ:")
            for i, example in enumerate(examples_config['negative_cases'], 1):
                text = Path(example['text']).read_text(encoding='utf-8').strip()
                json_p = Path(example['json_p']).read_text(encoding='utf-8').strip()
                json_n = Path(example['json_n']).read_text(encoding='utf-8').strip()
                
                examples_text.append(f"\nПРИМЕР {i}\n")
                examples_text.append(f"\nТЕКСТ:\n{text}\n")
                examples_text.append(f"\nНЕПРАВИЛЬНЫЙ JSON:\n{json_n}]\n")
                examples_text.append(f"\nОЖИДАЕМЫЙ JSON:\n{json_p}\n\n")

        return "\n".join(examples_text)

    async def process_batch(self, user_prompts: List[str]) -> List[Dict]:
        """Process a batch of prompts"""
        if not self.backend:
            self.backend = create_backend(self.model_config.backend, self.app_config)

        # Формируем промпты для каждого фрагмента
        prompts = [self._build_prompt(text) for text in user_prompts]

        start_time = perf_counter()
        
        # Process the batch
        raw_responses = await self.backend.generate(prompts)
        
        # Update statistics
        end_time = perf_counter()
        self.stats['total_time'] = end_time - start_time
        self.stats['num_requests'] = len(user_prompts)
        
        # Reset success/error counters
        self.stats['successful_requests'] = 0
        self.stats['failed_requests'] = 0
        self.stats['errors'] = {}
        
        # Collect token statistics and success rate from metrics and responses
        for (request_id, metrics), response in zip(self.backend.request_metrics.items(), raw_responses):
            input_tokens = metrics.get('input_tokens', 0)
            output_tokens = metrics.get('output_tokens', 0)
            total_tokens = input_tokens + output_tokens
            
            self.stats['total_input_tokens'] += input_tokens
            self.stats['total_output_tokens'] += output_tokens
            self.stats['max_input_tokens'] = max(self.stats['max_input_tokens'], input_tokens)
            self.stats['max_output_tokens'] = max(self.stats['max_output_tokens'], output_tokens)
            self.stats['max_total_tokens'] = max(self.stats['max_total_tokens'], total_tokens)
            
            # Check success status from response
            if response.get('success', False) and not response.get('error'):
                self.stats['successful_requests'] += 1
            else:
                self.stats['failed_requests'] += 1
                error_msg = response.get('error', 'Unknown error')
                self.stats['errors'][error_msg] = self.stats['errors'].get(error_msg, 0) + 1
        
        # Calculate success rate
        self.stats['success_rate'] = self.stats['successful_requests'] / self.stats['num_requests'] if self.stats['num_requests'] > 0 else 0.0
        
        # Log statistics
        logger.info(f"Batch processing statistics:")
        logger.info(f"Total time: {self.stats['total_time']:.2f} seconds")
        logger.info(f"Number of requests: {self.stats['num_requests']}")
        logger.info(f"Successful requests: {self.stats['successful_requests']}")
        logger.info(f"Failed requests: {self.stats['failed_requests']}")
        logger.info(f"Success rate: {self.stats['success_rate']:.2%}")
        if self.stats['errors']:
            logger.info("Errors:")
            for error, count in self.stats['errors'].items():
                logger.info(f"  - {error}: {count} times")
        logger.info(f"Total input tokens: {self.stats['total_input_tokens']}")
        logger.info(f"Total output tokens: {self.stats['total_output_tokens']}")
        logger.info(f"Max input tokens: {self.stats['max_input_tokens']}")
        logger.info(f"Max output tokens: {self.stats['max_output_tokens']}")
        logger.info(f"Max total tokens: {self.stats['max_total_tokens']}")
        
        return raw_responses

    def _build_prompt(self, text: str) -> str:
        """Формирует промпт с использованием шаблона"""
        return self.user_prompt_template.replace("{text}", text)

    # def _parse_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
    #     """Парсит ответ LLM в структурированный формат"""
    #     try:
    #         if isinstance(response, dict) and "response" in response:
    #             return json5.loads(response["response"])
    #         return response
    #     except json.JSONDecodeError as e:
    #         return {"error": str(e), "raw_response": response}
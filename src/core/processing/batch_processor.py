from typing import List, Dict, Any, Tuple, Optional
from ..backends import create_backend
from ..config.model_config import ModelConfig
from ..config.app_config import AppConfig
from pathlib import Path
import yaml
import asyncio
from time import perf_counter
from loguru import logger
import re
import json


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
            'errors': {},
            'retries': 0,  # Total number of retries
            'max_retries': 0  # Maximum number of retries for a single request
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
                
                examples_text.append(f"ПРИМЕР {i} ")
                examples_text.append(f"ТЕКСТ:{text}")
                examples_text.append(f"ОЖИДАЕМЫЙ JSON:{json_p}")
        
        # Обрабатываем negative_cases
        if ('negative_cases' in examples_config) and \
           examples_config['negative_cases']:
            examples_text.append("ОТРИЦАТЕЛЬНЫЕ ПРИМЕРЫ:")
            for i, example in enumerate(examples_config['negative_cases'], 1):
                text = Path(example['text']).read_text(encoding='utf-8').strip()
                json_p = Path(example['json_p']).read_text(encoding='utf-8').strip()
                json_n = Path(example['json_n']).read_text(encoding='utf-8').strip()
                
                examples_text.append(f"ПРИМЕР {i}")
                examples_text.append(f"ТЕКСТ:{text}")
                examples_text.append(f"НЕПРАВИЛЬНЫЙ JSON:{json_n}]")
                examples_text.append(f"ОЖИДАЕМЫЙ JSON:{json_p}")

        return "".join(examples_text)

    async def _process_response(self, raw_response: Dict, prompt: str) -> Tuple[Dict, Optional[str], Optional[List[str]]]:
        """Process a single response by extracting and parsing JSON content
        
        Args:
            raw_response: Raw response from the backend
            
        Returns:
            Tuple of (processed_response, error_message, correction_errors)
            If successful, processed_response contains the parsed JSON, error_message is None, and correction_errors is None
            If failed, processed_response contains error info, error_message contains the error, and correction_errors contains list of errors to fix
        """
        try:
            # Extract content from choices[0].message.content
            content = raw_response.get("choices", [{}])[0].get("message", {}).get("content")
            if not content:
                raise ValueError("No content found in response")
            
            # Try to parse JSON from content
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if not json_match:
                raise ValueError("No JSON structure found in content")
            
            json_str = json_match.group()
            parsed = json.loads(json_str)
            
            # Verify the parsed response if validation_rules are configured
            if self.app_config.processing.validation and 'validation_rules' in self.app_config.processing.validation:
                verification = await self.backend.verify_parsed_response(prompt, parsed, self.app_config.processing.validation.get('validation_rules'))
                if not verification.is_valid:
                    return {
                        "error": verification.error_message,
                        "raw_response": content
                    }, verification.error_message, verification.correction_errors
            
            # If we got here, the response is valid
            return parsed, None, None
            
        except (json.JSONDecodeError, ValueError) as e:
            error_msg = str(e)
            return {
                "error": error_msg,
                "raw_response": content if 'content' in locals() else str(raw_response)
            }, error_msg, None

    async def process_batch(self, user_prompts: List[str]) -> List[Dict]:
        """Process a batch of prompts"""
        if not self.backend:
            self.backend = create_backend(self.model_config.backend, self.app_config)

        start_time = perf_counter()
        
        # Process the batch
        prompts = [self._build_prompt(text) for text in user_prompts]
        raw_responses = await self.backend.generate(prompts)
        
        # Process responses and retry failed ones
        max_retries = getattr(self.app_config.processing.validation, 'max_retries', 3)
        results = []
        failed_indices = []
        previous_results = [None] * len(user_prompts)  # Store previous results for each prompt
        correction_errors = [None] * len(user_prompts)  # Store correction errors for each prompt
        
        # First pass - process all responses
        for i, raw_response in enumerate(raw_responses):
            result, error, errors = await self._process_response(raw_response, prompts[i])
            results.append(result)
            if error:
                logger.error(f"Error processing response for prompt {i}: {error}")
                failed_indices.append(i)
                if errors:
                    correction_errors[i] = errors
        
        # Second pass - retry failed prompts
        for i in failed_indices:
            attempts = 0
            while attempts < max_retries:
                attempts += 1  # Count attempt before making the request
                
                # Build prompt with previous result and errors
                prompt = self._build_prompt(
                    user_prompts[i],
                    previous_results[i],
                    correction_errors[i]
                )
                
                # Get response from backend for failed prompt
                retry_response = await self.backend.generate([prompt])
                if not retry_response or not retry_response[0].get("success"):
                    logger.error(f"Failed to get response from backend for prompt {i} (attempt {attempts}/{max_retries})")
                    if attempts == max_retries:
                        break
                    continue
                
                result, error, errors = await self._process_response(retry_response[0], prompts[i])
                if not error:
                    results[i] = result
                    break
                
                # Store result and errors for next attempt
                previous_results[i] = result
                if errors:
                    if correction_errors[i] is None:
                        correction_errors[i] = []
                    correction_errors[i].extend(errors)
                
                logger.error(f"Error processing retry response for prompt {i} (attempt {attempts}/{max_retries}): {error}")
                if attempts == max_retries:
                    results[i] = result
            
            # Update retry statistics
            self.stats['retries'] += attempts
            self.stats['max_retries'] = max(self.stats['max_retries'], attempts)
        
        # Update statistics
        end_time = perf_counter()
        self.stats['total_time'] = end_time - start_time
        self.stats['num_requests'] = len(user_prompts)
        
        # Reset success/error counters
        self.stats['successful_requests'] = 0
        self.stats['failed_requests'] = 0
        self.stats['errors'] = {}
        
        # Collect token statistics and success rate from metrics and responses
        for (request_id, metrics), response in zip(self.backend.request_metrics.items(), results):
            input_tokens = metrics.get('input_tokens', 0)
            output_tokens = metrics.get('output_tokens', 0)
            total_tokens = input_tokens + output_tokens
            
            self.stats['total_input_tokens'] += input_tokens
            self.stats['total_output_tokens'] += output_tokens
            self.stats['max_input_tokens'] = max(self.stats['max_input_tokens'], input_tokens)
            self.stats['max_output_tokens'] = max(self.stats['max_output_tokens'], output_tokens)
            self.stats['max_total_tokens'] = max(self.stats['max_total_tokens'], total_tokens)
            
            # Check success status from response
            if not response.get('error'):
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
        logger.info(f"Total retries: {self.stats['retries']}")
        logger.info(f"Max retries per request: {self.stats['max_retries']}")
        if self.stats['errors']:
            logger.info("Errors:")
            for error, count in self.stats['errors'].items():
                logger.info(f"  - {error}: {count} times")
        logger.info(f"Total input tokens: {self.stats['total_input_tokens']}")
        logger.info(f"Total output tokens: {self.stats['total_output_tokens']}")
        logger.info(f"Max input tokens: {self.stats['max_input_tokens']}")
        logger.info(f"Max output tokens: {self.stats['max_output_tokens']}")
        logger.info(f"Max total tokens: {self.stats['max_total_tokens']}")
        
        return results

    def _build_prompt(self, text: str, previous_result: Optional[Dict] = None, correction_errors: Optional[List[str]] = None) -> str:
        """Build prompt with optional previous result and correction errors"""
        prompt = self.user_prompt_template.replace("{text}", text)
        
        # Check if template has previous_result placeholder
        if "{previous_result}" in prompt:
            if previous_result is None:
                # For JSON prompts, use null, for text prompts use empty string
                if prompt.strip().startswith("{"):
                    previous_result_str = "null"
                else:
                    previous_result_str = ""
            else:
                previous_result_str = json.dumps(previous_result, ensure_ascii=False, indent=2)
            
            prompt = prompt.replace("{previous_result}", previous_result_str)
        
        return prompt

    # def _parse_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
    #     """Парсит ответ LLM в структурированный формат"""
    #     try:
    #         if isinstance(response, dict) and "response" in response:
    #             return json5.loads(response["response"])
    #         return response
    #     except json.JSONDecodeError as e:
    #         return {"error": str(e), "raw_response": response}
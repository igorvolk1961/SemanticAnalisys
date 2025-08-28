from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
import yaml
import asyncio
from time import perf_counter
from loguru import logger
import re
import json


class BatchProcessor:
    def __init__(self, model_config: Dict, app_config: Dict):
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
        prompt_file_name = app_config['paths']['prompt']
        try:
            with open(prompt_file_name, 'r', encoding='utf-8') as f_user_prompt_template:
                self.user_prompt_template = f_user_prompt_template.read()
        except Exception as e:
            raise ValueError(f"Error loading user_prompt: {e}")

        examples = self.load_examples(app_config)
        self.user_prompt_template = self.user_prompt_template.replace("{examples}", examples)


    def load_examples(self, app_config: Dict):
        # Загружаем YAML-файл с примерами
        yaml_path = app_config['paths']['examples']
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
        # For now, return mock results since we don't have backend integration
        logger.info(f"Processing {len(user_prompts)} prompts for topic fragmentation")
        
        results = []
        for i, prompt in enumerate(user_prompts):
            # Mock result - in real implementation this would call LLM
            result = {
                "reasoning": f"Mock reasoning for prompt {i+1}",
                "fragments": [
                    {
                        "fragment_number": 1,
                        "topic": f"Topic {i+1}",
                        "content": prompt[:100] + "..." if len(prompt) > 100 else prompt
                    }
                ]
            }
            results.append(result)
        
        logger.info(f"Topic fragmentation completed: {len(results)} results")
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

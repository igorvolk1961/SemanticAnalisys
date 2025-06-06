from typing import List, Dict, Any
from core.backends import create_backend
from core.config.model_config import ModelConfig
from core.config.app_config import AppConfig
from pathlib import Path
import yaml


class BatchProcessor:
    def __init__(self, model_config: ModelConfig, app_config: AppConfig):
        self.config = model_config
        self.backend = create_backend(model_config.backend, app_config)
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
        if ('positive_cases' in examples_config) and 
           (len(examples_config['positive_cases']) > 0) :
            examples_text.append("ПОЛОЖИТЕЛЬНЫЕ ПРИМЕРЫ:")
            for i, example in enumerate(examples_config['positive_cases'], 1):
                text = Path(example['text']).read_text(encoding='utf-8').strip()
                json_p = Path(example['json_p']).read_text(encoding='utf-8').strip()
                
                examples_text.append(f"\nПРИМЕР {i} \n")
                examples_text.append(f"\nТЕКСТ:\n{text}\n")
                examples_text.append(f"\nОЖИДАЕМЫЙ JSON:\n{json_p}\n\n")
        
        # Обрабатываем negative_cases
        if ('negative_cases' in examples_config) and
           (len(examples_config['negative_cases']) > 0):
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

    async def process_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Обрабатывает пакет текстов и возвращает структурированные данные"""
        user_prompts = [self._build_prompt(text) for text in texts]
        if self.backend:
          raw_responses = await self.backend.generate(user_prompts)
#          return [self._parse_response(response) for response in raw_responses]
          return raw_responses
        else:
          return []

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
"""
Сервис для валидации замен тире с помощью LLM
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from utils.dash_analysis_strategy import DashAnalysisStrategy, ModelConfig, create_default_model_configs
from backends.base_backend import BaseBackend


class DashValidationService:
    """Сервис для валидации замен тире"""
    
    def __init__(self, llm_backend: BaseBackend, model_type: str = "medium"):
        self.llm_backend = llm_backend
        self.model_configs = create_default_model_configs()
        self.strategy = DashAnalysisStrategy(self.model_configs[model_type])
        
        # Загружаем промпты
        self.full_prompt = self._load_full_prompt()
        self.compact_prompt = self._load_compact_prompt()
    
    async def validate_dash_replacements(self, fragment_text: str, dash_replacements: List[Dict]) -> List[Dict]:
        """
        Валидирует замены тире в фрагменте
        
        Args:
            fragment_text: Текст фрагмента
            dash_replacements: Список предложенных замен тире
            
        Returns:
            Список валидированных замен
        """
        if not dash_replacements:
            return []
        
        # Определяем стратегию анализа
        dash_positions = [replacement.get('dash_position', 0) for replacement in dash_replacements]
        strategy = self.strategy.get_analysis_strategy(fragment_text, dash_positions)
        
        logger.info(f"Используем стратегию анализа: {strategy} для {len(dash_replacements)} тире")
        
        if strategy == "batch":
            return await self._validate_batch(fragment_text, dash_replacements)
        else:
            return await self._validate_individual(fragment_text, dash_replacements)
    
    async def _validate_batch(self, fragment_text: str, dash_replacements: List[Dict]) -> List[Dict]:
        """Batch валидация - анализируем все тире сразу"""
        try:
            # Формируем промпт для batch анализа
            replacements_text = self._format_replacements_for_prompt(dash_replacements)
            prompt = self.full_prompt.format(
                text=fragment_text,
                replacements=replacements_text
            )
            
            # Отправляем запрос к LLM
            response_data = await self.llm_backend.generate_single(prompt)
            response = response_data.get('content', '') if response_data.get('success') else ''
            
            # Парсим ответ
            result = self._parse_llm_response(response)
            
            # Объединяем результаты с исходными данными
            return self._merge_validation_results(dash_replacements, result)
            
        except Exception as e:
            logger.error(f"Ошибка batch валидации: {e}")
            # Позволяем ошибке всплыть до уровня FragmentLLMEllipsisValidationStage
            raise Exception(f"Ошибка batch валидации: {e}")
    
    async def _validate_individual(self, fragment_text: str, dash_replacements: List[Dict]) -> List[Dict]:
        """Individual валидация - анализируем каждое тире отдельно"""
        logger.info(f"Начинаем individual валидацию для {len(dash_replacements)} тире")
        results = []
        
        for replacement in dash_replacements:
            try:
                # Получаем контекст вокруг тире
                dash_position = replacement.get('dash_position', 0)
                context_text = self.strategy.get_context_for_dash(fragment_text, dash_position)
                
                # Формируем промпт для individual анализа
                prompt = self.compact_prompt.format(
                    text=context_text,
                    replacements=json.dumps([replacement], ensure_ascii=False, indent=2)
                )
                
                # Отправляем запрос к LLM
                response_data = await self.llm_backend.generate_single(prompt)
                response = response_data.get('content', '') if response_data.get('success') else ''
                
                # Логируем ответ для отладки
                logger.info(f"LLM ответ для тире {i+1}: '{response}'")
                logger.info(f"Длина ответа: {len(response)} символов")
                
                # Парсим ответ
                result = self._parse_llm_response(response)
                
                # Добавляем результат
                if result and result.get('validations'):
                    validation = result['validations'][0]
                    results.append({
                        **replacement,
                        'validation': validation
                    })
                else:
                    results.append(self._create_fallback_result(replacement))
                    
            except Exception as e:
                logger.error(f"Ошибка individual валидации для тире: {e}")
                # Позволяем ошибке всплыть до уровня FragmentLLMEllipsisValidationStage
                raise Exception(f"Ошибка валидации тире: {e}")
        
        return results
    
    def _format_replacements_for_prompt(self, dash_replacements: List[Dict]) -> str:
        """Форматирует замены для промпта"""
        formatted = []
        for i, replacement in enumerate(dash_replacements, 1):
            formatted.append(f"{i}. {replacement.get('text', '')} → {replacement.get('replacement', '')}")
        return "\n".join(formatted)
    
    def _parse_llm_response(self, response: str) -> Optional[Dict]:
        """Парсит ответ LLM"""
        try:
            logger.info(f"Парсим ответ LLM: '{response}'")
            # Ищем JSON в ответе
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                
                # Проверяем, не обрезан ли JSON
                if not json_str.strip().endswith('}'):
                    logger.warning("JSON обрезан, пытаемся дополнить")
                    # Пытаемся найти последнюю закрывающую скобку
                    if '"validations"' in json_str and not json_str.strip().endswith(']'):
                        json_str += ']'
                    if not json_str.strip().endswith('}'):
                        json_str += '}'
                
                return json.loads(json_str)
            else:
                logger.warning("Не найден JSON в ответе LLM")
                return None
                
        except json.JSONDecodeError as e:
            logger.error(f"Ошибка парсинга JSON: {e}")
            logger.error(f"Проблемный JSON: {json_str}")
            return None
    
    def _merge_validation_results(self, dash_replacements: List[Dict], validation_result: Dict) -> List[Dict]:
        """Объединяет результаты валидации с исходными данными"""
        results = []
        validations = validation_result.get('validations', [])
        
        for i, replacement in enumerate(dash_replacements):
            if i < len(validations):
                validation = validations[i]
                results.append({
                    **replacement,
                    'validation': validation
                })
            else:
                results.append(self._create_fallback_result(replacement))
        
        return results
    
    def _create_fallback_results(self, dash_replacements: List[Dict]) -> List[Dict]:
        """Создает fallback результаты при ошибке"""
        return [self._create_fallback_result(replacement) for replacement in dash_replacements]
    
    def _create_fallback_result(self, replacement: Dict) -> Dict:
        """Создает fallback результат для одного тире"""
        return {
            **replacement,
            'validation': {
                'replacement_needed': True,
                'replacement_correct': True,
                'correct_replacement': replacement.get('replacement'),
                'reasoning': "Ошибка валидации - принята предложенная замена"
            }
        }
    
    def _load_full_prompt(self) -> str:
        """Загружает полный промпт"""
        prompt_path = Path(__file__).parent.parent.parent / "prompts" / "prompt_validate_dash_replacements.json5"
        try:
            with open(prompt_path, 'r', encoding='utf-8') as f:
                prompt_data = json.load(f)
                return self._format_full_prompt(prompt_data)
        except Exception as e:
            logger.error(f"Ошибка загрузки полного промпта: {e}")
            return self._get_default_prompt()
    
    def _load_compact_prompt(self) -> str:
        """Загружает компактный промпт"""
        prompt_path = Path(__file__).parent.parent.parent / "prompts" / "prompt_validate_dash_replacements.txt"
        try:
            with open(prompt_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Ошибка загрузки компактного промпта: {e}")
            return self._get_default_prompt()
    
    def _format_full_prompt(self, prompt_data: Dict) -> str:
        """Форматирует полный промпт из JSON"""
        system = prompt_data.get('system', '')
        instructions = '\n'.join(prompt_data.get('instructions', []))
        
        return f"""{system}

{instructions}

Исходный текст: {{text}}

Предложенные замены тире:
{{replacements}}

Ответ в формате JSON согласно шаблону в промпте."""
    
    def _get_default_prompt(self) -> str:
        """Возвращает промпт по умолчанию"""
        return """Проверь замены тире в тексте.

Текст: {text}
Замены: {replacements}

Ответ в формате JSON с полями: original_text, proposed_replacement, replacement_needed, replacement_correct, correct_replacement, reasoning"""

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
        
        # Загружаем промпт
        self.full_prompt = self._load_full_prompt()
    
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
        
        for i, replacement in enumerate(dash_replacements):
            try:
                logger.info(f"=== Обработка тире {i+1}/{len(dash_replacements)} ===")
                logger.info(f"Исходное тире: '{replacement.get('text', '')}'")
                logger.info(f"Предложенная замена: '{replacement.get('replacement', '')}'")
                
                # Используем полный текст фрагмента как контекст
                logger.info(f"Полный текст фрагмента: '{fragment_text}'")
                
                # Формируем промпт для individual анализа (используем полный промпт)
                replacements_text = self._format_replacements_for_prompt([replacement])
                prompt = self.full_prompt.format(
                    text=fragment_text,
                    replacements=replacements_text
                )
                
                logger.info(f"=== Промпт для LLM ===")
                logger.info(f"Промпт (первые 500 символов): {prompt[:500]}...")
                
                # Отправляем запрос к LLM
                logger.info("Отправляем запрос к LLM...")
                response_data = await self.llm_backend.generate_single(prompt)
                logger.info(f"Получен ответ от LLM: success={response_data.get('success')}")
                
                response = response_data.get('content', '') if response_data.get('success') else ''
                logger.info(f"Извлеченный контент: '{response}'")
                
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
            logger.info(f"=== Парсинг ответа LLM ===")
            logger.info(f"Полный ответ: '{response}'")
            logger.info(f"Длина ответа: {len(response)} символов")
            
            # Ищем JSON в ответе
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            logger.info(f"Найденные индексы: start={start_idx}, end={end_idx}")
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = response[start_idx:end_idx]
                logger.info(f"Извлеченный JSON: '{json_str}'")
                logger.info(f"Длина JSON: {len(json_str)} символов")
                
                # Проверяем, не обрезан ли JSON
                if not json_str.strip().endswith('}'):
                    logger.warning("JSON обрезан, пытаемся дополнить")
                    # Пытаемся найти последнюю закрывающую скобку
                    if '"validations"' in json_str and not json_str.strip().endswith(']'):
                        json_str += ']'
                    if not json_str.strip().endswith('}'):
                        json_str += '}'
                    logger.info(f"Дополненный JSON: '{json_str}'")
                
                logger.info(f"Пытаемся распарсить JSON...")
                result = json.loads(json_str)
                logger.info(f"JSON успешно распарсен: {result}")
                return result
            else:
                logger.warning("Не найден JSON в ответе LLM")
                logger.warning(f"start_idx={start_idx}, end_idx={end_idx}")
                return None
                
        except json.JSONDecodeError as e:
            logger.error(f"=== ОШИБКА ПАРСИНГА JSON ===")
            logger.error(f"Ошибка: {e}")
            logger.error(f"Проблемный JSON: '{json_str}'")
            logger.error(f"Позиция ошибки: {e.pos if hasattr(e, 'pos') else 'неизвестно'}")
            logger.error(f"Строка ошибки: {e.lineno if hasattr(e, 'lineno') else 'неизвестно'}")
            logger.error(f"Колонка ошибки: {e.colno if hasattr(e, 'colno') else 'неизвестно'}")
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
    
    def _format_full_prompt(self, prompt_data: Dict) -> str:
        """Форматирует полный промпт из JSON"""
        system = prompt_data.get('system', '')
        instructions = '\n'.join(prompt_data.get('instructions', []))
        
        # Добавляем критерии валидации
        validation_criteria = prompt_data.get('validation_criteria', {})
        dash_functions = validation_criteria.get('dash_functions', [])
        
        criteria_text = "\n\nКРИТЕРИИ ВАЛИДАЦИИ:\n"
        for func in dash_functions:
            criteria_text += f"\n{func.get('type', 'unknown')}: {func.get('description', '')}\n"
            criteria_text += f"  Замена нужна: {func.get('replacement_needed', False)}\n"
            if func.get('needs_llm_resolution', False):
                criteria_text += f"  Требует LLM валидации: Да\n"
            examples = func.get('examples', [])
            if examples:
                criteria_text += f"  Примеры: {', '.join(examples)}\n"
        
        # Добавляем примеры
        examples = prompt_data.get('examples', [])
        examples_text = "\n\nПРИМЕРЫ:\n"
        for i, example in enumerate(examples, 1):
            examples_text += f"\nПример {i}:\n"
            input_data = example.get('input', {})
            output_data = example.get('output', {})
            examples_text += f"Исходный текст: {input_data.get('text', '')}\n"
            examples_text += f"Предложенная замена: {input_data.get('proposed_replacement', '')}\n"
            examples_text += f"Обоснование: {output_data.get('reasoning', '')}\n"
            examples_text += f"Замена нужна: {output_data.get('replacement_needed', False)}\n"
            examples_text += f"Замена корректна: {output_data.get('replacement_correct', False)}\n"
            if output_data.get('correct_replacement'):
                examples_text += f"Правильная замена: {output_data['correct_replacement']}\n"
        
        # Добавляем шаблон ответа
        response_template = prompt_data.get('response_template', {})
        template_text = "\n\nШАБЛОН ОТВЕТА:\n"
        template_text += json.dumps(response_template, ensure_ascii=False, indent=2)
        
        return f"""{system}

{instructions}{criteria_text}{examples_text}{template_text}

Исходный текст: {{text}}

Предложенные замены тире:
{{replacements}}

Ответ в формате JSON согласно шаблону выше."""
    
    def _get_default_prompt(self) -> str:
        """Возвращает промпт по умолчанию"""
        return """Проверь замены тире в тексте.

Текст: {text}
Замены: {replacements}

Ответ в формате JSON с полями: original_text, proposed_replacement, replacement_needed, replacement_correct, correct_replacement, reasoning"""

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

from backends.base_backend import BaseBackend


class DashValidationService:
    """Сервис для валидации замен тире"""
    
    def __init__(self, llm_backend: BaseBackend, model_type: str = "medium"):
        self.llm_backend = llm_backend
        
        # Загружаем промпт
        self.full_prompt = self._load_full_prompt()
    
    async def validate_dash_replacements(self, fragment_text: str, dash_replacements: List[Dict]) -> List[Dict]:
        """
        Валидирует замены тире в фрагменте (индивидуальная обработка)
        
        Args:
            fragment_text: Текст фрагмента
            dash_replacements: Список предложенных замен тире
            
        Returns:
            Список валидированных замен
        """
        if not dash_replacements:
            return []
        
        logger.info(f"Валидируем {len(dash_replacements)} тире индивидуально")
        return await self._validate_individual(fragment_text, dash_replacements)
    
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
                
                # Формируем JSON промпт для individual анализа
                prompt = self._create_json_prompt(fragment_text, [replacement])
                
                logger.info(f"=== Промпт для LLM ===")
                logger.info(f"Промпт ({len(prompt)} символов, первые 500 символов): {prompt[:500]}...")
                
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
                if result:
                    results.append({
                        **replacement,
                        'validation': result
                    })
                else:
                    logger.warning(f"❌ LLM не вернул валидацию для маркера: text='{replacement.get('text')}', replacement='{replacement.get('replacement')}'")
                    # Не добавляем маркер в результаты, если нет валидации от LLM
                    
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
        
        logger.info(f"Сопоставляем {len(dash_replacements)} маркеров с {len(validations)} валидациями")
        
        for i, replacement in enumerate(dash_replacements):
            logger.info(f"Маркер {i+1}: text='{replacement.get('text')}', replacement='{replacement.get('replacement')}'")
            
            # Ищем соответствующую валидацию по тексту и замене
            matching_validation = None
            for j, validation in enumerate(validations):
                logger.info(f"  Валидация {j+1}: original_text='{validation.get('original_text')}', proposed_replacement='{validation.get('proposed_replacement')}'")
                if (validation.get('original_text') == replacement.get('text') and 
                    validation.get('proposed_replacement') == replacement.get('replacement')):
                    matching_validation = validation
                    logger.info(f"  ✅ Найдено совпадение!")
                    break
            
            if matching_validation:
                results.append({
                    **replacement,
                    'validation': matching_validation
                })
                logger.info(f"  ✅ Использована валидация от LLM")
            else:
                # Если валидация не найдена, НЕ создаем fallback результат
                logger.warning(f"  ❌ Валидация не найдена для маркера: text='{replacement.get('text')}', replacement='{replacement.get('replacement')}'")
                # Не добавляем маркер в результаты, если нет валидации от LLM
        
        return results
    
    
    def _load_full_prompt(self) -> str:
        """Загружает полный промпт"""
        prompt_path = Path(__file__).parent.parent.parent / "prompts" / "prompt_validate_dash_replacements.json5"
        try:
            import json5
            with open(prompt_path, 'r', encoding='utf-8') as f:
                prompt_data = json5.load(f)
                return self._format_full_prompt(prompt_data)
        except ImportError:
            # Fallback: попробуем обычный JSON
            try:
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    prompt_data = json.load(f)
                    return self._format_full_prompt(prompt_data)
            except Exception as e:
                logger.error(f"Ошибка загрузки полного промпта (JSON): {e}")
                return self._get_default_prompt()
        except Exception as e:
            logger.error(f"Ошибка загрузки полного промпта (JSON5): {e}")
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
    
    def _create_context_with_brackets(self, fragment_text: str, dash_replacements: List[Dict], tokens: List[Dict]) -> str:
        """Создает контекст с выделением заменяемых фрагментов угловыми скобками"""
        # Создаем копию текста для модификации
        context_text = fragment_text
        
        # Сортируем замены по позиции в тексте (от конца к началу, чтобы не сбить индексы)
        sorted_replacements = sorted(dash_replacements, key=lambda x: x.get('dash_position', 0), reverse=True)
        
        for replacement in sorted_replacements:
            token_indices = replacement.get('token_indices', [])
            if not token_indices:
                # Если нет индексов токенов, выбрасываем исключение
                logger.error("Отсутствуют индексы токенов для маркера")
                raise ValueError("Отсутствуют обязательные индексы токенов для маркера тире")
            
            # Собираем текст по индексам токенов
            # Сначала собираем текст до первого индекса
            before_text = self._join_tokens_with_spaces(tokens, 0, token_indices[0])
            
            # Собираем текст заменяемого фрагмента
            fragment_text_content = self._join_tokens_with_spaces(tokens, token_indices[0], token_indices[-1] + 1)
            
            # Собираем текст после последнего индекса
            after_text = self._join_tokens_with_spaces(tokens, token_indices[-1] + 1, len(tokens))
            
            # Создаем контекст с угловыми скобками
            context_text = before_text + f" <<{fragment_text_content}>>" + after_text
            
            logger.info(f"Выделен фрагмент по индексам токенов: <<{fragment_text_content}>>")
        
        return context_text
    
    def _join_tokens_with_spaces(self, tokens: List[Dict], start_idx: int, end_idx: int) -> str:
        """Соединяет токены с пробелами, кроме знаков препинания"""
        if start_idx >= end_idx or start_idx >= len(tokens):
            return ""
        
        result_parts = []
        open_bracket_marks = {'{', '[', '('}
        punctuation_marks_after = {',', '.', '!', '?', '…', ':', ';','}', ']', ')'}
        
        for i in range(start_idx, min(end_idx, len(tokens))):
            token_text = tokens[i].get('text', '')
            if token_text:
                result_parts.append(token_text)
                
                # Добавляем пробел, если следующий токен не является знаком препинания из списка и сам токен не является открывающей скобкой
                if i + 1 < end_idx and i + 1 < len(tokens):
                    next_token_text = tokens[i + 1].get('text', '')
                    if next_token_text and next_token_text not in punctuation_marks_after:
                        if tokens[i].get('text', '') not in open_bracket_marks:
                            result_parts.append(' ')
        
        return ''.join(result_parts)
    
    def _create_json_prompt(self, fragment_text: str, dash_replacements: List[Dict]) -> str:
        """Создает структурированный JSON промпт для LLM"""
        # Загружаем JSON5 как текст, сохраняя комментарии и диапазоны
        prompt_path = Path(__file__).parent.parent.parent / "prompts" / "prompt_validate_dash_replacements.json5"
        
        with open(prompt_path, 'r', encoding='utf-8') as f:
            prompt_template = f.read()
        
        # Создаем контекст с угловыми скобками
        # Получаем токены из первого маркера (они должны быть одинаковыми для всех маркеров)
        tokens = dash_replacements[0].get('tokens', []) if dash_replacements else []
        context_with_brackets = self._create_context_with_brackets(fragment_text, dash_replacements, tokens)
        
        logger.info(f"=== КОНТЕКСТ С УГЛОВЫМИ СКОБКАМИ ===")
        logger.info(context_with_brackets)
        
        # Заменяем placeholders в шаблоне
        prompt_template = prompt_template.replace('{{full_fragment_text}}', json.dumps(context_with_brackets, ensure_ascii=False))
        
        # Для каждого replacement создаем отдельный промпт
        prompts = []
        for replacement in dash_replacements:
            current_prompt = prompt_template.replace('{{original_text}}', json.dumps(replacement.get('text', ''), ensure_ascii=False))
            current_prompt = current_prompt.replace('{{proposed_replacement}}', json.dumps(replacement.get('replacement', ''), ensure_ascii=False))
            prompts.append(current_prompt)
        
        # Если один replacement, возвращаем его как строку
        if len(prompts) == 1:
            return prompts[0]
        # Если несколько, возвращаем как массив
        else:
            return json.dumps(prompts, ensure_ascii=False, indent=2)
    
    def _load_prompt_data(self) -> Dict:
        """Загружает данные промпта из JSON5 файла"""
        prompt_path = Path(__file__).parent.parent.parent / "prompts" / "prompt_validate_dash_replacements.json5"
        try:
            import json5
            with open(prompt_path, 'r', encoding='utf-8') as f:
                return json5.load(f)
        except ImportError:
            # Fallback: попробуем обычный JSON
            try:
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Ошибка загрузки промпта (JSON): {e}")
                return {}
        except Exception as e:
            logger.error(f"Ошибка загрузки промпта (JSON5): {e}")
            return {}
    
    def _get_default_prompt(self) -> str:
        """Возвращает промпт по умолчанию"""
        return """Проверь замены тире в тексте.

Текст: {text}
Замены: {replacements}

Ответ в формате JSON с полями: original_text, proposed_replacement, replacement_needed, replacement_correct, correct_replacement, reasoning"""

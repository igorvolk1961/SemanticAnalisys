"""
Этап 3: Использование LLM для разрешения кореференций в сложных случаях
"""

import sys
from pathlib import Path
from loguru import logger
from typing import List, Dict, Optional

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    CoreferenceResult
)
from .fragment_base import BaseFragmentStage


class FragmentLLMCoreferenceStage(BaseFragmentStage):
    """Этап LLM разрешения кореференций для сложных случаев"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.LLM_COREFERENCE)
        self.llm_processor = None
        # Убираем вызов _init_llm_processor() из конструктора
        # Инициализация будет происходить лениво при необходимости
    
    def _init_llm_processor(self):
        """Инициализация LLM процессора"""
        try:
            from processing.llm_batch_processor import LLMBatchProcessor
            self.llm_processor = LLMBatchProcessor()
            logger.info("LLM процессор для кореференций инициализирован")
        except Exception as e:
            logger.error(f"Ошибка инициализации LLM процессора: {e}")
            self.llm_processor = None
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """LLM разрешение кореференций"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "llm_coreference" in state.stages_to_skip:
            logger.info(f"Пропускаем llm_coreference для фрагмента {state.fragment_id}")
            state.current_stage = self.stage_name
            return state
        
        if not self.llm_processor:
            # Ленивая инициализация LLM процессора только при необходимости
            self._init_llm_processor()
            
        if not self.llm_processor:
            self._handle_error(state, Exception("LLM процессор не инициализирован"))
            return state
        
        try:
            # Проверяем конфигурацию отладки
            from config import ConfigManager
            config_manager = ConfigManager()
            config = config_manager.get_config()
            debug_config = config.get("debug", {})
            force_restart_from_stage = debug_config.get("force_restart_from_stage", None)
            
            # Если указан принудительный перезапуск с этого этапа, не используем кэш
            if force_restart_from_stage == "llm_coreference":
                logger.info("Принудительный перезапуск с этапа llm_coreference - игнорируем кэш")
            else:
                # Проверяем кэш только если нет принудительного перезапуска
                cache_key = f"llm_coreference:{state.document_id}:{state.global_fragment_number}"
                cached_result = self._load_from_cache(state, cache_key)
                if cached_result:
                    state.llm_coreference = CoreferenceResult(**cached_result)
                    state.current_stage = self.stage_name
                    self._log_stage_end(state)
                    return state
            
            # Получаем текст для обработки
            text = state.content
            if state.simple_coreference:
                # Используем уже разрешенный текст
                text = state.simple_coreference.resolved_text
            
            # Определяем сложные случаи кореференций
            complex_cases = self._identify_complex_cases(text)
            
            if not complex_cases:
                # Нет сложных случаев, используем результат простого разрешения
                if state.simple_coreference:
                    state.llm_coreference = state.simple_coreference
                    state.llm_coreference.method = "simple_rules_only"
                else:
                    # Создаем пустой результат
                    result = CoreferenceResult(
                        resolved_text=text,
                        coreference_chains=[],
                        confidence=1.0,
                        method="no_coreferences"
                    )
                    state.llm_coreference = result
            else:
                # Обрабатываем сложные случаи с помощью LLM
                resolved_text, coreference_chains = await self._resolve_with_llm(text, complex_cases)
                
                # Объединяем с результатами простого разрешения
                if state.simple_coreference:
                    coreference_chains.extend(state.simple_coreference.coreference_chains)
                
                # Вычисляем уверенность
                confidence = self._calculate_llm_confidence(coreference_chains)
                
                # Создаем результат
                result = CoreferenceResult(
                    resolved_text=resolved_text,
                    coreference_chains=coreference_chains,
                    confidence=confidence,
                    method="llm_enhanced"
                )
                state.llm_coreference = result
            
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            cache_key = f"llm_coreference:{state.document_id}:{state.global_fragment_number}"
            self._save_to_cache(state, cache_key, state.llm_coreference.dict())
            
            self._log_stage_end(state)
            logger.info(f"LLM разрешение кореференций завершено: {len(state.llm_coreference.coreference_chains)} цепочек")
            
        except Exception as e:
            self._handle_error(state, e)
        
        return state
    
    def _identify_complex_cases(self, text: str) -> list:
        """Идентификация сложных случаев кореференций"""
        complex_cases = []
        
        # Сложные местоимения
        complex_pronouns = [
            "который", "которая", "которое", "которые",
            "чей", "чья", "чьё", "чьи",
            "сам", "сама", "само", "сами",
            "весь", "вся", "всё", "все"
        ]
        
        # Ищем сложные местоимения
        for pronoun in complex_pronouns:
            if pronoun in text.lower():
                complex_cases.append({
                    "type": "complex_pronoun",
                    "pronoun": pronoun,
                    "context": self._get_context(text, pronoun)
                })
        
        # Неоднозначные кореференции
        ambiguous_patterns = [
            r"он\s+[а-я]+\s+он",  # "он ... он"
            r"она\s+[а-я]+\s+она",  # "она ... она"
            r"оно\s+[а-я]+\s+оно",  # "оно ... оно"
        ]
        
        import re
        for pattern in ambiguous_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                complex_cases.append({
                    "type": "ambiguous_reference",
                    "text": match.group(),
                    "position": match.start()
                })
        
        return complex_cases
    
    def _get_context(self, text: str, pronoun: str, context_size: int = 100) -> str:
        """Получение контекста вокруг местоимения"""
        pos = text.lower().find(pronoun.lower())
        if pos == -1:
            return ""
        
        start = max(0, pos - context_size)
        end = min(len(text), pos + len(pronoun) + context_size)
        return text[start:end]
    
    async def _resolve_with_llm(self, text: str, complex_cases: list) -> tuple[str, list]:
        """Разрешение сложных кореференций с помощью LLM"""
        # Создаем промпт для LLM
        prompt = self._create_coreference_prompt(text, complex_cases)
        
        try:
            # Отправляем запрос к LLM
            response = await self.llm_processor.process_batch([prompt])
            
            if response and len(response) > 0:
                # Парсим ответ LLM
                resolved_text, coreference_chains = self._parse_llm_response(response[0])
                return resolved_text, coreference_chains
            else:
                logger.warning("LLM не вернул ответ для разрешения кореференций")
                return text, []
                
        except Exception as e:
            logger.error(f"Ошибка LLM разрешения кореференций: {e}")
            return text, []
    
    def _create_coreference_prompt(self, text: str, complex_cases: list) -> str:
        """Создание промпта для LLM"""
        prompt = f"""
Задача: Разрешить кореференции в тексте.

Текст: {text}

Сложные случаи кореференций:
"""
        
        for i, case in enumerate(complex_cases, 1):
            prompt += f"{i}. {case['type']}: {case.get('pronoun', case.get('text', ''))}\n"
        
        prompt += """
Инструкции:
1. Найдите все местоимения и определите их антецеденты
2. Замените местоимения на соответствующие антецеденты
3. Сохраните смысл и грамматическую корректность текста
4. Верните результат в формате JSON:
{
    "resolved_text": "текст с разрешенными кореференциями",
    "coreference_chains": [
        {
            "pronoun": "местоимение",
            "antecedent": "антецедент",
            "confidence": 0.9
        }
    ]
}
"""
        return prompt
    
    def _parse_llm_response(self, response: str) -> tuple[str, list]:
        """Парсинг ответа LLM"""
        try:
            import json
            # Пытаемся извлечь JSON из ответа
            json_start = response.find('{')
            json_end = response.rfind('}') + 1
            
            if json_start != -1 and json_end > json_start:
                json_str = response[json_start:json_end]
                data = json.loads(json_str)
                
                resolved_text = data.get("resolved_text", response)
                coreference_chains = data.get("coreference_chains", [])
                
                return resolved_text, coreference_chains
            else:
                # Если JSON не найден, возвращаем исходный текст
                return response, []
                
        except Exception as e:
            logger.error(f"Ошибка парсинга ответа LLM: {e}")
            return response, []
    
    def _calculate_llm_confidence(self, coreference_chains: list) -> float:
        """Вычисление уверенности LLM в разрешении кореференций"""
        if not coreference_chains:
            return 1.0
        
        # Для LLM используем более высокую базовую уверенность
        total_confidence = sum(chain.get("confidence", 0.8) for chain in coreference_chains)
        return min(1.0, total_confidence / len(coreference_chains))

    async def _resolve_unresolved_pronouns_with_llm(self, text: str, tokens: List[Dict], 
                                                   unresolved_pronouns: List[Dict]) -> List[Dict]:
        """Разрешает неразрешенные местоимения с помощью LLM"""
        resolved_coreferences = []
        
        if not unresolved_pronouns:
            return resolved_coreferences
        
        # Инициализируем LLM процессор при необходимости
        if not self.llm_processor:
            self._init_llm_processor()
        
        if not self.llm_processor:
            logger.warning("LLM процессор не инициализирован, возвращаем пустой результат")
            return resolved_coreferences
        
        for pronoun_data in unresolved_pronouns:
            try:
                # Получаем данные местоимения
                pronoun_token_id = pronoun_data["pronoun_token_id"]
                pronoun_text = pronoun_data["pronoun_text"]
                candidates = pronoun_data.get("candidates", [])
                
                # Ищем токен местоимения в списке токенов
                pronoun_token = None
                for token in tokens:
                    if str(token.get("slovnet_id", token.get("id", 0))) == str(pronoun_token_id):
                        pronoun_token = token
                        break
                
                if not pronoun_token:
                    logger.warning(f"Токен местоимения {pronoun_token_id} не найден")
                    continue
                
                # Получаем контекст вокруг местоимения
                context = self._get_pronoun_context(text, pronoun_token, tokens)
                
                # Формируем промпт для LLM с учетом кандидатов
                prompt = self._create_coreference_prompt_with_candidates(pronoun_text, context, candidates)
                
                # Отправляем запрос к LLM
                llm_response = await self.llm_processor.process_text(prompt)
                
                # Парсим ответ LLM, используя список кандидатов
                resolved_referent = self._parse_llm_coreference_response_with_candidates(llm_response, candidates)
                
                if resolved_referent:
                    # Создаем цепочку кореференций
                    chain = {
                        "pronoun_token_id": pronoun_token_id,
                        "pronoun_text": pronoun_text,
                        "referent_token_id": resolved_referent["token_id"],
                        "referent_text": resolved_referent["text"],
                        "confidence": 0.8,  # Уверенность LLM ниже, чем у простых правил
                        "method": "llm"
                    }
                    resolved_coreferences.append(chain)
                    logger.info(f"LLM разрешил кореференцию: {pronoun_text} -> {resolved_referent['text']}")
                else:
                    logger.warning(f"LLM не смог разрешить кореференцию для {pronoun_text}")
                
            except Exception as e:
                logger.error(f"Ошибка при разрешении кореференции для {pronoun_data.get('pronoun_text', 'unknown')}: {e}")
                continue
        
        return resolved_coreferences
    
    def _get_pronoun_context(self, text: str, pronoun_token: Dict, all_tokens: List[Dict]) -> str:
        """Получает контекст вокруг местоимения"""
        try:
            # Определяем границы предложения
            sentence_start = 0
            sentence_end = len(text)
            
            # Ищем границы предложения по токенам
            for token in all_tokens:
                if token.get("text") in [".", "!", "?", "..."]:
                    if token.get("slovnet_id") == pronoun_token.get("slovnet_id"):
                        # Нашли конец предложения с местоимением
                        sentence_end = token.get("end", len(text))
                        break
            
            # Ищем начало предложения
            for i in range(len(all_tokens) - 1, -1, -1):
                token = all_tokens[i]
                if token.get("text") in [".", "!", "?", "..."]:
                    if token.get("end", 0) < pronoun_token.get("start", 0):
                        sentence_start = token.get("end", 0)
                        break
            
            # Извлекаем контекст (предложение + предыдущее предложение)
            context_text = text[sentence_start:sentence_end].strip()
            
            # Добавляем предыдущее предложение для лучшего контекста
            if sentence_start > 0:
                prev_sentence_start = 0
                for i in range(len(all_tokens) - 1, -1, -1):
                    token = all_tokens[i]
                    if token.get("end", 0) < sentence_start:
                        prev_sentence_start = token.get("end", 0)
                        break
                
                if prev_sentence_start < sentence_start:
                    prev_context = text[prev_sentence_start:sentence_start].strip()
                    if prev_context:
                        context_text = prev_context + " " + context_text
            
            return context_text
            
        except Exception as e:
            logger.error(f"Ошибка при получении контекста: {e}")
            return text[:200] + "..."  # Возвращаем начало текста как fallback
    
    def _create_coreference_prompt(self, pronoun_text: str, context: str) -> str:
        """Создает промпт для LLM для разрешения кореференции"""
        prompt = f"""
Задача: Разрешить кореференцию для местоимения "{pronoun_text}" в следующем тексте.

Текст: {context}

Инструкции:
1. Определите, на какое существительное или местоимение ссылается "{pronoun_text}"
2. Учтите грамматические признаки (род, число, падеж)
3. Учтите семантическую связность и логику текста
4. Верните только слово-референт, без дополнительных пояснений

Ответ (только слово-референт):
"""
        return prompt.strip()
    
    def _create_coreference_prompt_with_candidates(self, pronoun_text: str, context: str, candidates: List[Dict]) -> str:
        """Создает промпт для LLM для разрешения кореференции с учетом кандидатов"""
        candidates_list = []
        for i, candidate in enumerate(candidates, 1):
            candidates_list.append(f"{i}. {candidate['text']} (часть речи: {candidate.get('pos', 'неизвестно')})")
        
        candidates_text = "\n".join(candidates_list) if candidates_list else "Кандидаты не найдены"
        
        prompt = f"""
Задача: Разрешить кореференцию для местоимения "{pronoun_text}" в следующем тексте.

Текст: {context}

Возможные кандидаты в референты:
{candidates_text}

Инструкции:
1. Определите, на какой из предложенных кандидатов ссылается "{pronoun_text}"
2. Учтите грамматические признаки (род, число, падеж)
3. Учтите семантическую связность и логику текста
4. Верните только номер кандидата (1, 2, 3...) или слово-референт

Ответ (номер кандидата или слово-референт):
"""
        return prompt.strip()
    
    def _parse_llm_coreference_response(self, llm_response: str, tokens: List[Dict]) -> Optional[Dict]:
        """Парсит ответ LLM и находит соответствующий токен"""
        if not llm_response:
            return None
        
        # Очищаем ответ от лишних символов
        clean_response = llm_response.strip().strip('"').strip("'").strip(".")
        
        # Ищем токен с таким текстом
        for token in tokens:
            if token.get("text", "").lower() == clean_response.lower():
                return token
        
        # Если точное совпадение не найдено, ищем частичное
        for token in tokens:
            if clean_response.lower() in token.get("text", "").lower():
                return token
        
        return None
    
    def _parse_llm_coreference_response_with_candidates(self, llm_response: str, candidates: List[Dict]) -> Optional[Dict]:
        """Парсит ответ LLM с учетом списка кандидатов"""
        if not llm_response or not candidates:
            return None
        
        # Очищаем ответ от лишних символов
        clean_response = llm_response.strip().strip('"').strip("'").strip(".")
        
        # Сначала пытаемся распарсить как номер кандидата
        try:
            candidate_number = int(clean_response)
            if 1 <= candidate_number <= len(candidates):
                return candidates[candidate_number - 1]
        except ValueError:
            pass
        
        # Если не номер, ищем по тексту среди кандидатов
        for candidate in candidates:
            if candidate.get("text", "").lower() == clean_response.lower():
                return candidate
        
        # Если точное совпадение не найдено, ищем частичное
        for candidate in candidates:
            if clean_response.lower() in candidate.get("text", "").lower():
                return candidate
        
        return None
    
    def _calculate_combined_confidence(self, simple_confidence: float, 
                                     llm_resolutions: List[Dict]) -> float:
        """Вычисляет комбинированную уверенность"""
        if not llm_resolutions:
            return simple_confidence
        
        # Вычисляем среднюю уверенность LLM решений
        llm_confidence = sum(resolution.get("confidence", 0.8) for resolution in llm_resolutions) / len(llm_resolutions)
        
        # Взвешенная средняя: простые правила имеют больший вес
        simple_weight = 0.7
        llm_weight = 0.3
        
        combined_confidence = (simple_confidence * simple_weight + llm_confidence * llm_weight)
        return round(combined_confidence, 2)

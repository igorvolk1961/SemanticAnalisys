"""
Этап 3: Использование LLM для разрешения кореференций в сложных случаях
"""

import sys
from pathlib import Path
from loguru import logger
from typing import List, Dict, Optional
import json

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    CoreferenceResult
)
from .fragment_base import BaseFragmentStage


class FragmentLLMCoreferenceStage(BaseFragmentStage):
    """Этап LLM разрешения кореференций для неразрешенных местоимений"""
    
    def __init__(self, llm_backend=None):
        super().__init__(FragmentProcessingStage.LLM_COREFERENCE)
        self.llm_backend = llm_backend
        self.llm_processor = None
        # Убираем вызов _init_llm_processor() из конструктора
        # Инициализация будет происходить лениво при необходимости
    
    def _init_llm_processor(self):
        """Инициализация LLM процессора"""
        try:
            from processing.llm_batch_processor import LLMBatchProcessor
            from config import config as app_config
            
            # Создаем конфигурацию бэкенда
            backend_config = app_config.get_backend_config()
            
            # Создаем конфигурацию приложения для LLM процессора
            llm_app_config = {
                "max_tokens": 2000,
                "temperature": 0.1,
                "timeout": 30
            }
            
            self.llm_processor = LLMBatchProcessor(backend_config, llm_app_config)
            logger.info("LLM процессор для кореференций инициализирован")
        except Exception as e:
            logger.error(f"Ошибка инициализации LLM процессора: {e}")
            self.llm_processor = None
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """LLM разрешение кореференций для неразрешенных местоимений"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "llm_coreference" in state.stages_to_skip:
            logger.info(f"Пропускаем llm_coreference для фрагмента {state.fragment_id}")
            state.current_stage = self.stage_name
            return state
        
        # Проверяем, есть ли неразрешенные местоимения от предыдущего этапа
        logger.info(f"Проверяем simple_coreference для фрагмента {state.fragment_id}")
        logger.info(f"state.simple_coreference: {state.simple_coreference}")
        
        # Если simple_coreference отсутствует, пытаемся загрузить из кэша
        if not state.simple_coreference:
            logger.info("state.simple_coreference отсутствует, пытаемся загрузить из кэша")
            simple_cache_key = f"simple_coreference:{state.document_id}:{state.global_fragment_number}"
            cached_simple_result = self._load_from_cache(state, simple_cache_key, ignore_force_restart=True)
            if cached_simple_result:
                state.simple_coreference = CoreferenceResult(**cached_simple_result)
                logger.info("simple_coreference загружен из кэша")
            else:
                logger.warning("simple_coreference не найден в кэше")
        
        # Если linguistic_analysis отсутствует, пытаемся загрузить из кэша (нужен для токенов)
        if not state.linguistic_analysis:
            logger.info("state.linguistic_analysis отсутствует, пытаемся загрузить из кэша")
            linguistic_cache_key = f"linguistic_analysis:{state.document_id}:{state.global_fragment_number}"
            cached_linguistic_result = self._load_from_cache(state, linguistic_cache_key, ignore_force_restart=True)
            if cached_linguistic_result:
                from fragment_models.fragment_processing_stages import LinguisticAnalysisResult
                state.linguistic_analysis = LinguisticAnalysisResult(**cached_linguistic_result)
                logger.info("linguistic_analysis загружен из кэша")
            else:
                logger.warning("linguistic_analysis не найден в кэше")
        
        if state.simple_coreference:
            logger.info(f"state.simple_coreference.unresolved_pronouns: {state.simple_coreference.unresolved_pronouns}")
            logger.info(f"Количество неразрешенных местоимений: {len(state.simple_coreference.unresolved_pronouns) if state.simple_coreference.unresolved_pronouns else 0}")
        else:
            logger.info("state.simple_coreference равно None")
        
        if not state.simple_coreference or not state.simple_coreference.unresolved_pronouns:
            logger.info(f"Нет неразрешенных местоимений для фрагмента {state.fragment_id}, пропускаем LLM кореференцию")
            # Создаем пустой результат
            result = CoreferenceResult(
                resolved_text=state.content,
                coreference_chains=state.simple_coreference.coreference_chains if state.simple_coreference else [],
                method="no_unresolved_pronouns"
            )
            state.llm_coreference = result
            state.current_stage = self.stage_name
            self._log_stage_end(state)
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
            
            # Получаем неразрешенные местоимения
            unresolved_pronouns = state.simple_coreference.unresolved_pronouns
            
            # Разрешаем каждое неразрешенное местоимение с помощью LLM
            llm_resolutions = await self._resolve_unresolved_pronouns_with_llm(
                state.content, 
                state.linguistic_analysis.tokens if state.linguistic_analysis else [],
                unresolved_pronouns
            )
            
            # Объединяем с результатами простого разрешения
            all_coreference_chains = []
            if state.simple_coreference and state.simple_coreference.coreference_chains:
                all_coreference_chains.extend(state.simple_coreference.coreference_chains)
            
            if llm_resolutions:
                all_coreference_chains.extend(llm_resolutions)
            
            # Создаем результат
            result = CoreferenceResult(
                resolved_text=state.content,  # Текст остается исходным, изменения в coreference_chains
                coreference_chains=all_coreference_chains,
                method="llm_enhanced"
            )
            state.llm_coreference = result
            
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            cache_key = f"llm_coreference:{state.document_id}:{state.global_fragment_number}"
            # Проверяем, является ли объект Pydantic моделью
            if hasattr(state.llm_coreference, 'dict'):
                cache_data = state.llm_coreference.dict()
            else:
                cache_data = state.llm_coreference
            self._save_to_cache(state, cache_key, cache_data)
            
            self._log_stage_end(state)
            logger.info(f"LLM разрешение кореференций завершено: {len(llm_resolutions)} новых разрешений")
            
        except Exception as e:
            self._handle_error(state, e)
        
        return state
    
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
                
                if not candidates:
                    logger.warning(f"Нет кандидатов для местоимения {pronoun_text}, пропускаем")
                    continue
                
                # Ищем токен местоимения в списке токенов
                pronoun_token = None
                for token in tokens:
                    if str(token.get("slovnet_id", token.get("id", 0))) == str(pronoun_token_id):
                        pronoun_token = token
                        break
                
                if not pronoun_token:
                    logger.warning(f"Токен местоимения {pronoun_token_id} не найден")
                    continue
                
                # Создаем текст с тегами для LLM
                tagged_text = self._create_tagged_text(text, pronoun_token, candidates, tokens)
                
                # Создаем список кандидатов с морфологическими признаками
                candidates_with_features = self._prepare_candidates_with_features(candidates, tokens)
                
                # Формируем промпт для LLM
                prompt = self._create_llm_coreference_prompt(tagged_text, candidates_with_features, pronoun_text)
                
                # Отправляем запрос к LLM
                llm_responses = await self.llm_processor.process_batch([prompt])
                llm_response = llm_responses[0] if llm_responses else None
                                
                # Парсим ответ LLM
                resolution_result = self._parse_llm_coreference_response(llm_response, candidates, pronoun_token_id, pronoun_text)
                
                if resolution_result:
                    resolved_coreferences.append(resolution_result)
                    logger.info(f"LLM разрешил кореференцию: {pronoun_text} -> {resolution_result['referent_text']} (уверенность: {resolution_result['confidence']})")
                else:
                    logger.warning(f"LLM не смог разрешить кореференцию для {pronoun_text}")
                
            except Exception as e:
                logger.error(f"Ошибка при разрешении кореференции для {pronoun_data.get('pronoun_text', 'unknown')}: {e}")
                continue
        
        return resolved_coreferences
    
    def _create_tagged_text(self, text: str, pronoun_token: Dict, candidates: List[Dict], tokens: List[Dict]) -> str:
        """Создает текст с тегами для LLM: {PRON:местоимение} и {CANDIDAT:токен}"""
        tagged_text = text
        
        # Заменяем местоимение на тег
        pronoun_start = pronoun_token.get("start", 0)
        pronoun_end = pronoun_token.get("end", len(pronoun_token.get("text", "")))
        pronoun_text = pronoun_token.get("text", "")
        
        if pronoun_start < pronoun_end and pronoun_start < len(tagged_text):
            tagged_text = (
                tagged_text[:pronoun_start] + 
                f"{{PRON:{pronoun_text}}}" + 
                tagged_text[pronoun_end:]
            )
        
        # Заменяем кандидатов на теги
        for candidate in candidates:
            candidate_token_id = candidate.get("token_id")
            if candidate_token_id:
                # Ищем токен кандидата в списке токенов
                for token in tokens:
                    if str(token.get("slovnet_id", token.get("id", 0))) == str(candidate_token_id):
                        candidate_start = token.get("start", 0)
                        candidate_end = token.get("end", len(token.get("text", "")))
                        candidate_text = token.get("text", "")
                        
                        if candidate_start < candidate_end and candidate_start < len(tagged_text):
                            # Проверяем, что позиции не пересекаются с уже замененными
                            if not self._positions_overlap(candidate_start, candidate_end, pronoun_start, pronoun_end):
                                tagged_text = (
                                    tagged_text[:candidate_start] + 
                                    f"{{CANDIDAT:{candidate_text}}}" + 
                                    tagged_text[candidate_end:]
                                )
                        break
        
        return tagged_text
    
    def _positions_overlap(self, start1: int, end1: int, start2: int, end2: int) -> bool:
        """Проверяет, пересекаются ли позиции"""
        return not (end1 <= start2 or end2 <= start1)
    
    def _prepare_candidates_with_features(self, candidates: List[Dict], tokens: List[Dict]) -> List[Dict]:
        """Подготавливает список кандидатов с морфологическими признаками"""
        candidates_with_features = []
        
        for candidate in candidates:
            candidate_token_id = candidate.get("token_id")
            if candidate_token_id:
                # Ищем токен кандидата в списке токенов
                for token in tokens:
                    if str(token.get("slovnet_id", token.get("id", 0))) == str(candidate_token_id):
                        # Извлекаем морфологические признаки
                        feats = token.get("feats", {})
                        if isinstance(feats, dict):
                            gender = feats.get("Gender", "")
                            number = feats.get("Number", "")
                            case = feats.get("Case", "")
                            animacy = feats.get("Animacy", "")
                        else:
                            gender = number = case = animacy = ""
                        
                        candidate_with_features = {
                            "token_id": candidate_token_id,
                            "text": candidate.get("text", ""),
                            "pos": token.get("pos", ""),
                            "gender": gender,
                            "number": number,
                            "case": case,
                            "animacy": animacy
                        }
                        candidates_with_features.append(candidate_with_features)
                        break
        
        return candidates_with_features
    
    def _create_llm_coreference_prompt(self, tagged_text: str, candidates_with_features: List[Dict], pronoun_text: str) -> str:
        """Создает промпт для LLM с новым форматом"""
        candidates_text = ""
        for i, candidate in enumerate(candidates_with_features, 1):
            candidates_text += f"{i}. {candidate['text']} (token_id: {candidate['token_id']}) "
            candidates_text += f"(род: {candidate['gender']}, число: {candidate['number']}, "
            candidates_text += f"падеж: {candidate['case']}, одушевленность: {candidate['animacy']})\n"
        
        # Определяем число местоимения
        pronoun_number = self._get_pronoun_number(pronoun_text)
        
        if pronoun_number == "Plur":
            # Промпт для местоимений во множественном числе
            prompt = f"""
Задача: Разрешить кореференцию для местоимения "{pronoun_text}" (множественное число) в тексте.

Текст с тегами:
{tagged_text}

Кандидаты в референты:
{candidates_text}

Инструкции:
1. Проанализируйте контекст и выберите наиболее подходящий кандидат
2. Учтите, что все кандидаты уже прошли проверку грамматических признаков
3. Местоимение во множественном числе может ссылаться на группу существительных в единственном числе или на одно существительное во множественном числе
4. Сосредоточьтесь на семантической связности, логике текста и контексте
5. Оцените уверенность для каждого кандидата на основе смыслового анализа
6. ВАЖНО: Не копируйте примеры из инструкций - анализируйте реальные кандидаты и давайте свои оценки
7. ОБЯЗАТЕЛЬНО: В selected_candidate используйте token_id из списка кандидатов выше (НЕ номера 1,2,3...)
8. ОБЯЗАТЕЛЬНО: В candidate_scores создайте запись для ВСЕХ кандидатов с их token_id, оценкой (0.0-1.0) и объяснением

Верните результат в формате JSON:
{{
    "reasoning": [
        "Проверка соответствия грамматических признаков (род, число, падеж) между местоимением и кандидатами",
        "Анализ возможности группировки кандидатов для местоимения во множественном числе",
        "Анализ совместимости кандидатов с действиями и атрибутами в контексте",
        "Оценка близости кандидатов к местоимению в тексте",
        "Проверка связности повествования и отсутствия противоречий с контекстом"
    ],
    "selected_candidate": ["<token_id_выбранного_кандидата_1>", "<token_id_выбранного_кандидата_2>", ...],
    "candidate_scores": [
        {{"token_id": "<token_id_кандидата_1>", "score": <оценка_от_0_до_1>, "reason": "<объяснение_выбора>"}},
        {{"token_id": "<token_id_кандидата_2>", "score": <оценка_от_0_до_1>, "reason": "<объяснение_выбора>"}}
    ]
}}

Ответ (только JSON):
"""
        else:
            # Промпт для местоимений в единственном числе
            prompt = f"""
Задача: Разрешить кореференцию для местоимения "{pronoun_text}" (единственное число) в тексте.

Текст с тегами:
{tagged_text}

Кандидаты в референты:
{candidates_text}

Инструкции:
1. Проанализируйте контекст и выберите наиболее подходящий кандидат
2. Учтите, что все кандидаты уже прошли проверку грамматических признаков
3. Местоимение в единственном числе ссылается только на одно существительное или местоимение в единственном числе
4. Сосредоточьтесь на семантической связности, логике текста и контексте
5. Оцените уверенность для каждого кандидата на основе смыслового анализа
6. ВАЖНО: Не копируйте примеры из инструкций - анализируйте реальные кандидаты и давайте свои оценки
7. ОБЯЗАТЕЛЬНО: В selected_candidate используйте token_id из списка кандидатов выше (НЕ номера 1,2,3...)
8. ОБЯЗАТЕЛЬНО: В candidate_scores создайте запись для ВСЕХ кандидатов с их token_id, оценкой (0.0-1.0) и объяснением

Верните результат в формате JSON:
{{
    "reasoning": [
        "Проверка соответствия грамматических признаков (род, число, падеж) между местоимением и кандидатами",
        "Анализ совместимости кандидатов с действиями и атрибутами в контексте",
        "Оценка близости кандидатов к местоимению в тексте",
        "Проверка связности повествования и отсутствия противоречий с контекстом"
    ],
    "selected_candidate": "<token_id_выбранного_кандидата>",
    "candidate_scores": [
        {{"token_id": "<token_id_кандидата_1>", "score": <оценка_от_0_до_1>, "reason": "<объяснение_выбора>"}},
        {{"token_id": "<token_id_кандидата_2>", "score": <оценка_от_0_до_1>, "reason": "<объяснение_выбора>"}}
    ]
}}

Ответ (только JSON):
"""
        
        return prompt.strip()
    
    def _get_pronoun_number(self, pronoun_text: str) -> str:
        """Определяет число местоимения"""
        # Местоимения во множественном числе
        plural_pronouns = ["они", "их", "им", "ими", "них", "нами", "вами", "нами"]
        
        if pronoun_text.lower() in plural_pronouns:
            return "Plur"
        else:
            return "Sing"
    
    def _parse_llm_coreference_response(self, llm_response, candidates: List[Dict], 
                                       pronoun_token_id: str, pronoun_text: str) -> Optional[Dict]:
        """Парсит ответ LLM и создает результат разрешения кореференции"""
        if not llm_response:
            return None
        
        try:
            # llm_response уже готовый JSON объект
            if isinstance(llm_response, dict):
                if llm_response.get('error'):
                    logger.warning(f"LLM вернул ошибку: {llm_response.get('error')}")
                    return None
                data = llm_response
            else:
                # Если это строка, пытаемся распарсить как JSON
                data = json.loads(str(llm_response))
            
            # Получаем выбранного кандидата (может быть одиночный token_id или список token_id)
            selected_candidate_data = data.get("selected_candidate")
            if not selected_candidate_data:
                logger.warning(f"LLM не указал кандидата: {data}")
                return None
            
            # Создаем словарь для быстрого поиска кандидатов по token_id
            candidates_by_token_id = {candidate.get("token_id"): candidate for candidate in candidates}
            
            # Обрабатываем как одиночный выбор, так и группировку
            if isinstance(selected_candidate_data, str):
                # Одиночный выбор по token_id
                selected_token_id = selected_candidate_data
                if selected_token_id not in candidates_by_token_id:
                    logger.warning(f"LLM указал неверный token_id кандидата: {selected_token_id}")
                    return None
                selected_candidate = candidates_by_token_id[selected_token_id]
            elif isinstance(selected_candidate_data, list):
                # Группировка кандидатов по token_id
                if not selected_candidate_data:
                    logger.warning(f"LLM указал пустой список кандидатов: {data}")
                    return None
                
                # Проверяем все token_id в списке
                for token_id in selected_candidate_data:
                    if not isinstance(token_id, str) or token_id not in candidates_by_token_id:
                        logger.warning(f"LLM указал неверный token_id кандидата в группе: {token_id}")
                        return None
                
                # Берем первого кандидата из группы как основной референт
                selected_candidate = candidates_by_token_id[selected_candidate_data[0]]
            else:
                logger.warning(f"LLM указал неверный формат кандидата: {selected_candidate_data}")
                return None
            
            # Вычисляем уверенность из candidate_scores
            candidate_scores = data.get("candidate_scores", [])
            if candidate_scores:
                # Берем максимальную оценку из candidate_scores
                max_score = max(score.get("score", 0) for score in candidate_scores if isinstance(score, dict))
                confidence = max_score
            else:
                confidence = 0.8  # Значение по умолчанию
            
            # Создаем результат
            result = {
                "pronoun_token_id": pronoun_token_id,
                "pronoun_text": pronoun_text,
                "referent_token_id": selected_candidate.get("token_id"),
                "referent_text": selected_candidate.get("text"),
                "confidence": confidence,
                "method": "llm",
                "reasoning": data.get("reasoning", []),
                "candidate_scores": data.get("candidate_scores", []),
                "selected_candidates": selected_candidate_data,  # Сохраняем исходный выбор LLM
                "is_grouping": isinstance(selected_candidate_data, list)
            }
            
            return result
                
        except Exception as e:
            logger.error(f"Ошибка парсинга ответа LLM: {e}")
            return None
    


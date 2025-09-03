"""
Этап 2: Разрешение кореференций по правилам для личных местоимений
"""

import re
import sys
from pathlib import Path
from loguru import logger
from typing import List, Dict, Optional, Tuple

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))



from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    CoreferenceResult
)
from .fragment_base import BaseFragmentStage


class FragmentSimpleCoreferenceStage(BaseFragmentStage):
    """Этап простого разрешения кореференций для личных местоимений по правилам"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.SIMPLE_COREFERENCE)
        
        # Личные местоимения в различных формах
        self.personal_pronouns = {
            # 3-е лицо единственное число
            "он": {"case": "Nom", "number": "Sing", "gender": "Masc"},
            "его": {"case": "Gen", "number": "Sing", "gender": "Masc"},
            "ему": {"case": "Dat", "number": "Sing", "gender": "Masc"},
            "им": {"case": "Ins", "number": "Sing", "gender": "Masc"},
            "нем": {"case": "Loc", "number": "Sing", "gender": "Masc"},
            
            "она": {"case": "Nom", "number": "Sing", "gender": "Fem"},
            "её": {"case": "Gen", "number": "Sing", "gender": "Fem"},
            "ей": {"case": "Dat", "number": "Sing", "gender": "Fem"},
            "ею": {"case": "Ins", "number": "Sing", "gender": "Fem"},
            "ней": {"case": "Loc", "number": "Sing", "gender": "Fem"},
            
            "оно": {"case": "Nom", "number": "Sing", "gender": "Neut"},
            "его": {"case": "Gen", "number": "Sing", "gender": "Neut"},
            "ему": {"case": "Dat", "number": "Sing", "gender": "Neut"},
            "им": {"case": "Ins", "number": "Sing", "gender": "Neut"},
            "нем": {"case": "Loc", "number": "Sing", "gender": "Neut"},
            
            # 3-е лицо множественное число
            "они": {"case": "Nom", "number": "Plur", "gender": None},
            "их": {"case": "Gen", "number": "Plur", "gender": None},
            "им": {"case": "Dat", "number": "Plur", "gender": None},
            "ими": {"case": "Ins", "number": "Plur", "gender": None},
            "них": {"case": "Loc", "number": "Plur", "gender": None}
        }
        
        # Части речи, которые могут быть референтами
        self.referent_pos = ["NOUN", "PROPN", "PRON"]  # Существительное, имя собственное, местоимение
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Простое разрешение кореференций для личных местоимений"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "simple_coreference" in state.stages_to_skip:
            logger.info(f"Пропускаем simple_coreference для фрагмента {state.fragment_id}")
            state.current_stage = self.stage_name
            return state
        
        # Проверяем наличие результатов лингвистического анализа
        if not state.linguistic_analysis or not state.linguistic_analysis.tokens:
            logger.warning("Отсутствуют результаты лингвистического анализа, пытаемся загрузить из кэша")
            
            # Пытаемся загрузить из кэша
            cache_key = f"linguistic_analysis:{state.document_id}:{state.global_fragment_number}"
            cached_result = self._load_from_cache(state, cache_key)
            
            if cached_result:
                from fragment_models.fragment_processing_stages import LinguisticAnalysisResult
                state.linguistic_analysis = LinguisticAnalysisResult(**cached_result)
                logger.info("Результаты лингвистического анализа загружены из кэша")
            else:
                logger.warning("Результаты лингвистического анализа не найдены в кэше, выполняем этап заново")
                
                # Выполняем лингвистический анализ
                from stages.fragment_linguistic_analysis import FragmentLinguisticAnalysisStage
                linguistic_stage = FragmentLinguisticAnalysisStage()
                state = await linguistic_stage.process(state)
                
                # Проверяем, что анализ выполнился успешно
                if not state.linguistic_analysis or not state.linguistic_analysis.tokens:
                    logger.error("Не удалось выполнить лингвистический анализ")
                    self._handle_error(state, Exception("Не удалось выполнить лингвистический анализ"))
                    return state
                
                logger.info("Лингвистический анализ выполнен успешно")
        
        try:
            # Выполняем разрешение кореференций
            coreference_chains, unresolved_pronouns = self._resolve_personal_coreferences(
                state.linguistic_analysis.tokens,
                state.linguistic_analysis.sentences
            )
            
            # Определяем, нужно ли передавать на следующий этап
            needs_llm_resolution = self._needs_llm_resolution(coreference_chains, unresolved_pronouns)
            
            # Создаем результат
            result = CoreferenceResult(
                resolved_text="",  # Не используется в новой логике
                coreference_chains=coreference_chains,
                confidence=self._calculate_confidence(coreference_chains),
                method="simple_rules",
                needs_llm_resolution=needs_llm_resolution,
                unresolved_pronouns=unresolved_pronouns
            )
            
            # Сохраняем результат
            state.simple_coreference = result
            state.current_stage = self.stage_name
            
            # Сохраняем в кэш
            cache_key = f"simple_coreference:{state.document_id}:{state.global_fragment_number}"
            self._save_to_cache(state, cache_key, result.dict())
            
            self._log_stage_end(state)
            logger.info(f"Простое разрешение кореференций завершено: {len(coreference_chains)} разрешенных, {len(unresolved_pronouns)} неразрешенных")
            
        except Exception as e:
            self._handle_error(state, e)
        
        return state
    
    def _resolve_personal_coreferences(self, tokens: List[Dict], sentences: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """Разрешение кореференций для личных местоимений"""
        coreference_chains = []
        unresolved_pronouns = []
        
        # Группируем токены по предложениям
        sentence_tokens = self._group_tokens_by_sentences(tokens, sentences)
        
        # Обрабатываем каждое предложение
        for sentence_idx, sentence_data in enumerate(sentence_tokens):
            sentence_tokens_list = sentence_data["tokens"]
            
            for token in sentence_tokens_list:
                # Проверяем, является ли токен личным местоимением
                if self._is_personal_pronoun(token):
                    logger.info(f"Найдено личное местоимение: '{token.get('text')}' в предложении {sentence_idx}")
                    
                    # Ищем референт для местоимения
                    referent, candidates = self._find_referent_for_pronoun(
                        token, sentence_idx, sentence_tokens, tokens
                    )
                    
                    if referent:
                        # Создаем цепочку кореференций
                        chain = {
                            "pronoun_token_id": token.get("slovnet_id", str(token.get("id", 0))),
                            "pronoun_text": token["text"],
                            "referent_token_id": referent.get("slovnet_id", str(referent.get("id", 0))),
                            "referent_text": referent["text"],
                            "confidence": 1.0,  # Полная уверенность для простых правил
                            "method": "simple_rules"
                        }
                        coreference_chains.append(chain)
                        logger.info(f"✅ Разрешена кореференция: '{token.get('text')}' -> '{referent.get('text')}'")
                    else:
                        # Местоимение не разрешено - передаем кандидатов на LLM
                        candidate_token_ids = []
                        for candidate in candidates:
                            candidate_token_ids.append({
                                "token_id": candidate.get("slovnet_id", str(candidate.get("id", 0))),
                                "text": candidate["text"],
                                "pos": candidate.get("pos", ""),
                                "feats": candidate.get("feats", {})
                            })
                        
                        unresolved_pronoun = {
                            "pronoun_token_id": token.get("slovnet_id", str(token.get("id", 0))),
                            "pronoun_text": token["text"],
                            "referent_token_id": "0",  # Признак неразрешенного местоимения
                            "candidates": candidate_token_ids  # Список кандидатов для LLM
                        }
                        unresolved_pronouns.append(unresolved_pronoun)
                        logger.info(f"❌ Местоимение '{token.get('text')}' не разрешено, найдено кандидатов: {len(candidates)}")
        
        logger.info(f"Итоговый результат: {len(coreference_chains)} разрешенных кореференций, {len(unresolved_pronouns)} неразрешенных местоимений")
        return coreference_chains, unresolved_pronouns
    
    def _is_personal_pronoun(self, token: Dict) -> bool:
        """Проверяет, является ли токен личным местоимением"""
        token_text = token.get("text", "").lower()
        return token_text in self.personal_pronouns
    
    def _find_referent_for_pronoun(self, pronoun_token: Dict, sentence_idx: int, 
                                   sentence_tokens: List[Dict], all_tokens: List[Dict]) -> tuple[Optional[Dict], List[Dict]]:
        """Ищет референт для местоимения согласно правилам
        
        Returns:
            tuple: (referent_token, candidates_list)
            - referent_token: найденный референт (если однозначный) или None
            - candidates_list: список всех найденных кандидатов
        """
        pronoun_text = pronoun_token.get("text", "").lower()
        pronoun_info = self.personal_pronouns.get(pronoun_text)
        
        if not pronoun_info:
            return None, []
        
        # Получаем морфологические признаки местоимения
        pronoun_number = pronoun_info["number"]
        pronoun_gender = pronoun_info["gender"]
        
        # Ищем референт в текущем предложении
        current_sentence_candidates = self._find_candidates_in_sentence(
            sentence_tokens[sentence_idx]["tokens"], pronoun_number, pronoun_gender, pronoun_token
        )
        
        if len(current_sentence_candidates) == 1:
            # Однозначный кандидат в текущем предложении
            return current_sentence_candidates[0], current_sentence_candidates
        elif len(current_sentence_candidates) > 1:
            # Несколько кандидатов в текущем предложении - передаем на LLM
            return None, current_sentence_candidates
        
        # Ищем в предыдущих предложениях (максимум 2)
        for prev_sentence_idx in range(sentence_idx - 1, max(-1, sentence_idx - 3), -1):
            if prev_sentence_idx < 0:
                break
        
            prev_sentence_candidates = self._find_candidates_in_sentence(
                sentence_tokens[prev_sentence_idx]["tokens"], pronoun_number, pronoun_gender, pronoun_token
            )
            
            if len(prev_sentence_candidates) == 1:
                # Однозначный кандидат в предыдущем предложении
                return prev_sentence_candidates[0], prev_sentence_candidates
            elif len(prev_sentence_candidates) > 1:
                # Несколько кандидатов в предыдущем предложении - передаем на LLM
                return None, prev_sentence_candidates
        
        # Референт не найден
        return None, []
    
    def _find_candidates_in_sentence(self, sentence_tokens: List[Dict], 
                                   required_number: str, required_gender: Optional[str], 
                                   pronoun_token: Dict) -> List[Dict]:
        """Ищет кандидатов в референты в предложении"""
        candidates = []
        pronoun_id = pronoun_token.get("slovnet_id")
        
        for token in sentence_tokens:
            token_id = token.get("slovnet_id")
            token_text = token.get("text", "")
            
            # Проверяем, что токен не является самим местоимением
            if token_id == pronoun_id:
                continue
            
            # Проверяем, что токен находится ПЕРЕД местоимением по slovnet_id
            if token_id is None or pronoun_id is None:
                continue
                
            # Проверяем, что токен имеет меньший slovnet_id (находится раньше)
            try:
                if int(token_id) >= int(pronoun_id):
                    continue
            except (ValueError, TypeError):
                continue
            
            # Проверяем часть речи
            pos = token.get("pos", "")
            if pos not in self.referent_pos:
                continue
            
            # Проверяем число
            token_number = self._extract_number(token)
            # Местоимение в единственном числе может ссылаться только на слово в единственном числе
            # Местоимение во множественном числе может ссылаться как на слово во множественном числе, 
            # так и на группу слов в единственном числе, а также на pluralia tantum (Ptan)
            if required_number == "Sing" and token_number != "Sing":
                continue
            elif required_number == "Plur" and token_number not in ["Plur", "Sing", "Ptan"]:
                continue
            
            # Проверяем род (только для единственного числа)
            if required_number == "Sing" and required_gender:
                token_gender = self._extract_gender(token)
                if token_gender and token_gender != required_gender:
                    continue
            
            candidates.append(token)
        
        return candidates
    
    def _extract_number(self, token: Dict) -> str:
        """Извлекает число из морфологических признаков токена"""
        feats = token.get("feats", {})
        if isinstance(feats, dict):
            return feats.get("Number", "Sing")  # По умолчанию единственное число
        return "Sing"
    
    def _extract_gender(self, token: Dict) -> Optional[str]:
        """Извлекает род из морфологических признаков токена"""
        feats = token.get("feats", {})
        if isinstance(feats, dict):
            return feats.get("Gender")
        return None
    
    def _group_tokens_by_sentences(self, tokens: List[Dict], sentences: List[Dict]) -> List[Dict]:
        """Группирует токены по предложениям"""
        sentence_tokens = []
        
        for sentence in sentences:
            sentence_token_indices = sentence.get("tokens", [])
            sentence_tokens_list = []
            
            for token_idx in sentence_token_indices:
                if token_idx < len(tokens):
                    sentence_tokens_list.append(tokens[token_idx])
            
            sentence_tokens.append({
                "sentence_id": sentence.get("id", 0),
                "tokens": sentence_tokens_list
            })
        
        return sentence_tokens
    
    def _needs_llm_resolution(self, coreference_chains: List[Dict], 
                             unresolved_pronouns: List[Dict]) -> bool:
        """Определяет, нужна ли обработка LLM"""
        # Если есть неразрешенные местоимения, нужен LLM
        if unresolved_pronouns:
            return True
        
        # Если все местоимения разрешены однозначно, LLM не нужен
        return False
    
    def _calculate_confidence(self, coreference_chains: List[Dict]) -> float:
        """Вычисление общей уверенности в разрешении кореференций"""
        if not coreference_chains:
            return 0.0
        
        total_confidence = sum(chain["confidence"] for chain in coreference_chains)
        return total_confidence / len(coreference_chains)

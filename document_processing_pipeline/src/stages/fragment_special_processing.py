"""
Этап специальной обработки для добавления отсутствующих обстоятельств к размноженным глаголам.
"""

import re
from loguru import logger
from typing import List, Dict, Any, Tuple

from .fragment_base import BaseFragmentStage
from fragment_models.fragment_processing_stages import FragmentProcessingState, LinguisticAnalysisResult, FragmentProcessingStage
from utils.linguistic_analysis_utils import get_tokens, get_sentences, get_linguistic_analysis


class FragmentSpecialProcessingStage(BaseFragmentStage):
    """Этап специальной обработки для восстановления обстоятельств размноженных глаголов"""
    
    def __init__(self):
        super().__init__(FragmentProcessingStage.SPECIAL_PROCESSING)
        # Инициализируем этап лингвистического анализа для переанализа
        from .fragment_linguistic_analysis import FragmentLinguisticAnalysisStage
        self.linguistic_analysis_stage = FragmentLinguisticAnalysisStage()
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """
        Выполняет специальную обработку текста для добавления отсутствующих обстоятельств.
        
        Args:
            state: Состояние обработки фрагмента
            
        Returns:
            Обновленное состояние с результатами специальной обработки
        """
        self._log_stage_start(state)
        
        # Проверяем force_restart
        self._check_and_set_force_restart(state)
        
        # Если force_restart=True, загружаем результаты предыдущих этапов из кэша
        if state.force_restart:
            self._load_previous_stages_from_cache(state)
        
        # Определяем ключ кэша
        cache_key = f"{self.stage_name.value}:{state.document_id}:{state.global_fragment_number}"
        
        # Проверяем кэш (метод _load_from_cache уже учитывает флаг force_restart)
        cached_result = self._load_from_cache(state, cache_key)
        if cached_result:
            state.special_processing = LinguisticAnalysisResult(**cached_result)
            state.current_stage = self.stage_name
            self._log_stage_end(state)
            return state
        
        try:
            # Получаем актуальные данные с помощью утилит
            tokens = get_tokens(state)
            sentences = get_sentences(state)
            
            if not tokens:
                self._handle_error(state, Exception("Нет токенов для обработки"))
                return state
            
            # Получаем индексы из лингвистического анализа
            linguistic_analysis = get_linguistic_analysis(state)
            tokens_by_global_id = linguistic_analysis.tokens_by_global_id
            
            logger.debug(f"Обрабатываем {len(tokens)} токенов...")
            
            # Выполняем специальную обработку
            updated_text, tokens_changed = self._add_missing_circumstances(tokens, sentences, tokens_by_global_id)
            
            if tokens_changed:
                logger.info(f"Токены изменились, запускаем лингвистический анализ заново")
                # Создаем временное состояние для анализа
                temp_state = FragmentProcessingState(
                    document_id=state.document_id,
                    global_fragment_number=state.global_fragment_number,
                    fragment_number=state.fragment_number,
                    topic=state.topic,
                    content=updated_text,
                    fragment_id=state.fragment_id,
                    current_stage=FragmentProcessingStage.LINGUISTIC_ANALYSIS
                )
                # Выполняем лингвистический анализ без сохранения в кэш
                temp_state = await self.linguistic_analysis_stage.process(temp_state, save_to_cache=False)
                processed_linguistic_analysis = temp_state.linguistic_analysis
            else:
                logger.info("Токены не изменились, используем существующий лингвистический анализ")
                processed_linguistic_analysis = state.linguistic_analysis
            
            # Сохраняем результат
            state.special_processing = processed_linguistic_analysis
            state.current_stage = self.stage_name
            
            # Сохраняем результат в кэш
            self._save_to_cache(state, cache_key, processed_linguistic_analysis.dict())
            
            logger.info("✅ Специальная обработка завершена")
            
        except Exception as e:
            self._handle_error(state, e)
        
        self._log_stage_end(state)
        return state
    
    def _add_missing_circumstances(self, tokens: List[Dict], sentences: List[Dict], tokens_by_global_id: Dict[int, Dict]) -> Tuple[str, bool]:
        """
        Добавляет отсутствующие обстоятельства к размноженным глаголам.
        
        Args:
            tokens: Список токенов
            sentences: Список предложений
            tokens_by_global_id: Индекс токенов по global_id
            
        Returns:
            Tuple[новый текст, признак изменения токенов]
        """
        updated_tokens = tokens.copy()
        updated_sentences = sentences.copy()
        tokens_changed = False
        
        # Обрабатываем только предложения с двоеточием
        for sentence_idx, sentence in enumerate(sentences):
            if ':' not in sentence.get('text', ''):
                continue
                
            logger.debug(f"Обрабатываем предложение с двоеточием: {sentence.get('text', '')[:50]}...")
            
            # Получаем токены для этого предложения
            sentence_tokens = self._get_sentence_tokens(sentence, updated_tokens)
            
            # Обрабатываем предложение
            processed_tokens = self._process_sentence_with_colon(sentence, sentence_tokens, tokens_by_global_id)
            
            # Обновляем токены в общем списке
            if processed_tokens and len(processed_tokens) != len(sentence_tokens):
                # Находим индексы токенов предложения в общем списке
                sentence_token_ids = sentence.get('tokens', [])
                if sentence_token_ids:
                    # Заменяем токены предложения на обработанные
                    for i, token_id in enumerate(sentence_token_ids):
                        if i < len(processed_tokens) and token_id < len(updated_tokens):
                            updated_tokens[token_id] = processed_tokens[i]
                    
                    # Обновляем текст предложения
                    new_sentence_text = self._tokens_to_text(processed_tokens)
                    updated_sentences[sentence_idx] = {
                        **sentence,
                        'text': new_sentence_text
                    }
                    
                    tokens_changed = True
        
        # Формируем новый текст из обновленных предложений
        new_text = self._sentences_to_text(updated_sentences)
        
        return new_text, tokens_changed
    
    def _sentences_to_text(self, sentences: List[Dict]) -> str:
        """
        Преобразует список предложений в текст.
        
        Args:
            sentences: Список предложений
            
        Returns:
            Объединенный текст
        """
        return ' '.join(sentence.get('text', '') for sentence in sentences)
    
    def _process_sentence_with_colon(self, sentence: Dict, sentence_tokens: List[Dict], tokens_by_global_id: Dict[int, Dict]) -> List[Dict]:
        """
        Обрабатывает предложение с двоеточием, добавляя обстоятельства к размноженным глаголам.
        
        Args:
            sentence: Предложение
            sentence_tokens: Токены предложения
            
        Returns:
            Обработанные токены
        """
        # Находим все глаголы в предложении
        verbs = [t for t in sentence_tokens if t.get('pos') in ['VERB', 'AUX']]
        
        if len(verbs) < 2:
            return sentence_tokens
            
        # Группируем глаголы по тексту
        verb_groups = {}
        for verb in verbs:
            verb_text = verb.get('text', '').lower()
            if verb_text not in verb_groups:
                verb_groups[verb_text] = []
            verb_groups[verb_text].append(verb)
        
        # Обрабатываем группы повторяющихся глаголов
        processed_tokens = sentence_tokens.copy()
        
        for verb_text, verb_group in verb_groups.items():
            if len(verb_group) < 2:
                continue
                
            logger.debug(f"Найдена группа повторяющихся глаголов '{verb_text}': {len(verb_group)} штук")
            
            # Сортируем по позиции в предложении
            verb_group.sort(key=lambda v: v.get('spacy_index', 0))
            
            # Первый глагол - источник обстоятельств
            first_verb = verb_group[0]
            circumstances = self._find_circumstances_for_verb(first_verb, sentence_tokens)
            
            if not circumstances:
                logger.debug(f"Не найдены обстоятельства для глагола '{verb_text}'")
                continue
                
            logger.debug(f"Найдены обстоятельства для глагола '{verb_text}': {[c.get('text') for c in circumstances]}")
            
            # Добавляем обстоятельства к остальным глаголам
            for verb in verb_group[1:]:
                processed_tokens = self._insert_circumstances_before_verb_in_tokens(
                    processed_tokens, verb, circumstances, tokens_by_global_id
                )
        
        return processed_tokens
    
    def _find_circumstances_for_verb(self, verb_token: Dict, sentence_tokens: List[Dict]) -> List[Dict]:
        """
        Находит обстоятельства (obl зависимости) для глагола, включая все их зависимые токены.
        
        Args:
            verb_token: Глагол-токен
            sentence_tokens: Все токены предложения
            
        Returns:
            Список токенов-обстоятельств со всеми зависимыми токенами (кроме подлежащих), 
            упорядоченных по позиции в предложении
        """
        circumstances = []
        verb_local_index = verb_token.get('spacy_index')
        
        for token in sentence_tokens:
            # Проверяем, является ли токен обстоятельством этого глагола
            if (token.get('spacy_head') == verb_local_index and 
                token.get('spacy_dep') == 'obl'):
                circumstances.append(token)
                
                # Ищем все зависимые токены от этого обстоятельства (кроме подлежащих)
                dependent_tokens = self._find_dependent_tokens_for_circumstance(token, sentence_tokens)
                if dependent_tokens:
                    logger.debug(f"Найдены зависимые токены для обстоятельства '{token.get('text', '')}': {[t.get('text', '') for t in dependent_tokens]}")
                circumstances.extend(dependent_tokens)
        
        # Упорядочиваем обстоятельства по их позиции в предложении
        return sorted(circumstances, key=lambda x: x.get('spacy_index', 0))
    
    def _insert_circumstances_before_verb_in_tokens(self, tokens: List[Dict], verb_token: Dict, circumstances: List[Dict], tokens_by_global_id: Dict[int, Dict]) -> List[Dict]:
        """
        Вставляет обстоятельства перед глаголом в список токенов.
        
        Args:
            tokens: Список токенов
            verb_token: Глагол, перед которым нужно вставить
            circumstances: Обстоятельства для вставки
            tokens_by_global_id: Индекс токенов по global_id для быстрого поиска
            
        Returns:
            Обновленный список токенов
        """
        if not circumstances:
            return tokens
        
        # Находим позицию глагола в списке токенов
        verb_global_id = verb_token.get('global_id')
        if not verb_global_id:
            logger.warning(f"У глагола {verb_token.get('text')} отсутствует global_id")
            return tokens
            
        # Извлекаем числовой global_id
        try:
            if isinstance(verb_global_id, str) and '_' in verb_global_id:
                verb_global_id_num = int(verb_global_id.split('_')[1])
            else:
                verb_global_id_num = int(verb_global_id)
        except (ValueError, IndexError):
            logger.warning(f"Не удалось извлечь числовой global_id из '{verb_global_id}'")
            return tokens
            
        # Находим токен по индексу
        found_verb_token = tokens_by_global_id.get(verb_global_id_num)
        if not found_verb_token:
            logger.warning(f"Не найден глагол {verb_token.get('text')} в списке токенов")
            return tokens
            
        # Находим позицию глагола в списке токенов
        verb_index = tokens.index(found_verb_token)
        
        # Ищем последнюю запятую перед глаголом
        comma_index = -1
        for i in range(verb_index - 1, -1, -1):
            if tokens[i].get('text') == ',':
                comma_index = i
                break
        
        # Создаем новые токены для обстоятельств
        new_circumstance_tokens = []
        for circumstance in circumstances:
            # Создаем копию токена обстоятельства
            new_token = circumstance.copy()
            # Генерируем новый ID (можно использовать timestamp или другой механизм)
            new_token['id'] = f"{circumstance.get('id')}_copy_{len(new_circumstance_tokens)}"
            new_circumstance_tokens.append(new_token)
        
        # Вставляем обстоятельства
        insert_index = comma_index + 1 if comma_index != -1 else verb_index
        
        # Создаем новый список токенов
        new_tokens = tokens[:insert_index] + new_circumstance_tokens + tokens[insert_index:]
        
        logger.debug(f"Вставлено {len(new_circumstance_tokens)} обстоятельств перед глаголом '{verb_token.get('text')}'")
        
        return new_tokens
    
    def _tokens_to_text(self, tokens: List[Dict]) -> str:
        """
        Конвертирует список токенов обратно в текст.
        
        Args:
            tokens: Список токенов
            
        Returns:
            Текст
        """
        # Объединяем в текст
        text_parts = []
        for token in tokens:
            text = token.get('text', '')
            if text:
                text_parts.append(text)
        
        return ' '.join(text_parts)
    
    def _get_sentence_tokens(self, sentence: Dict, tokens: List[Dict]) -> List[Dict]:
        """
        Получает токены для конкретного предложения.
        
        Args:
            sentence: Предложение с атрибутом tokens
            tokens: Список всех токенов
            
        Returns:
            Список токенов, принадлежащих предложению
        """
        sentence_token_ids = sentence.get('tokens', [])
        sentence_tokens = [tokens[token_id] for token_id in sentence_token_ids if token_id < len(tokens)]
        return sentence_tokens
    
    def _find_dependent_tokens_for_circumstance(self, circumstance_token: Dict, sentence_tokens: List[Dict]) -> List[Dict]:
        """
        Находит все зависимые токены от обстоятельства, исключая подлежащие и дополнения 
        в именительном и винительном падежах.
        
        Args:
            circumstance_token: Токен обстоятельства
            sentence_tokens: Все токены предложения
            
        Returns:
            Список зависимых токенов (предлоги, определения, дополнения в других падежах и т.д.)
        """
        dependent_tokens = []
        circumstance_local_index = circumstance_token.get('spacy_index')
        
        for token in sentence_tokens:
            # Проверяем, является ли токен зависимым от обстоятельства
            if token.get('spacy_head') == circumstance_local_index:
                # Исключаем подлежащие (именительный падеж и винительный падеж, так как Spacy их иногда неправильно определяет)
                case = token.get('case', '')
                if case in ['Nom', 'Acc'] or token.get('pos') == 'PUNCT':
                    logger.debug(f"Пропускаем подлежащее/пунктуацию '{token.get('text', '')}' (case: {case}, pos: {token.get('pos')}) для обстоятельства '{circumstance_token.get('text', '')}'")
                    continue
                
                # Добавляем все остальные зависимые токены
                logger.debug(f"Добавляем зависимый токен '{token.get('text', '')}' (case: {case}) для обстоятельства '{circumstance_token.get('text', '')}'")
                dependent_tokens.append(token)
        
        return dependent_tokens

    def _find_preposition_for_circumstance(self, circumstance_token: Dict, sentence_tokens: List[Dict]) -> Dict:
        """
        Находит предлог для обстоятельства.
        
        Args:
            circumstance_token: Токен обстоятельства
            sentence_tokens: Все токены предложения
            
        Returns:
            Токен предлога или None, если не найден
        """
        circumstance_local_index = circumstance_token.get('spacy_index')
        
        for token in sentence_tokens:
            # Проверяем, является ли токен предлогом для этого обстоятельства
            if (token.get('spacy_head') == circumstance_local_index and 
                token.get('spacy_dep') == 'case' and
                token.get('pos') == 'ADP'):  # ADPOSITION (предлог)
                return token
        
        return None

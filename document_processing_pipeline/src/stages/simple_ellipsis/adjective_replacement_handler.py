from typing import List, Dict, Optional, Tuple
from .base_replacement_handler import BaseReplacementHandler


class AdjectiveReplacementHandler(BaseReplacementHandler):
    """Обработчик замены тире прилагательными"""
    
    def _can_handle_with_data(self, tokens: List[Dict], dash_token_idx: int, sentences: List[Dict]) -> Tuple[bool, Optional[Dict]]:
        """Проверяет, можно ли заменить тире прилагательным, и возвращает данные анализа"""
        try:
            # Получаем прилагательные справа от тире
            right_text, right_adjectives, right_tokens = self._get_text_and_adjectives_after_punctuation(tokens, dash_token_idx)
            
            # Проверяем базовые условия
            has_nouns_between = self._has_nouns_between_dash_and_punctuation(tokens, dash_token_idx)
            sentence_id = self._get_sentence_id_for_token(tokens, dash_token_idx)
            
            # Если есть прилагательные, ищем контекст двоеточия
            colon_context = None
            if right_adjectives:
                adjective = right_adjectives[0]
                colon_context = self._find_colon_context(tokens, dash_token_idx, adjective, sentence_id)
            
            # Проверяем условия для замены прилагательным
            can_handle = (
                len(right_adjectives) > 0 and
                not has_nouns_between and
                not self._has_verbs_in_tokens(right_tokens) and
                colon_context is not None
            )
            
            # Возвращаем результат и данные анализа
            analysis_data = {
                'right_text': right_text,
                'right_adjectives': right_adjectives,
                'colon_context': colon_context
            } if can_handle else None
            
            return can_handle, analysis_data
            
        except Exception as e:
            return False, None
    
    def _create_replacement(self, analysis_data: Dict, dash_token_idx: int, tokens: List[Dict]) -> Optional[Dict]:
        """Создает замену тире прилагательным"""
        if not analysis_data:
            return None
        
        right_adjectives = analysis_data.get('right_adjectives', [])
        right_text = analysis_data.get('right_text', '')
        colon_context = analysis_data.get('colon_context')
        
        if not right_adjectives or not colon_context:
            return None
        
        # Берем первое прилагательное
        adjective = right_adjectives[0]
        
        # Создаем замену
        return self._create_adjective_replacement(colon_context, adjective, right_text, dash_token_idx, tokens)
    
    def _get_text_and_adjectives_after_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> tuple:
        """Получает текст и прилагательные справа от тире до следующего знака препинания"""
        text_parts = []
        adjectives = []
        all_tokens = []
        
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            if pos == 'ADJ':
                adjectives.append(token)
            
            text_parts.append(token.get('text', ''))
            all_tokens.append(token)
        
        return ' '.join(text_parts), adjectives, all_tokens
    
    def _has_nouns_between_dash_and_punctuation(self, tokens: List[Dict], dash_token_idx: int) -> bool:
        """Проверяет, есть ли существительные между тире и следующим знаком препинания"""
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            if pos == 'NOUN':
                return True
        return False
    
    def _has_verbs_in_tokens(self, tokens: List[Dict]) -> bool:
        """Проверяет, есть ли глаголы в списке токенов"""
        return any(token.get('pos') == 'VERB' for token in tokens)
    
    def _find_colon_context(self, tokens: List[Dict], dash_token_idx: int, adjective: Dict, sentence_id: int) -> Optional[Dict]:
        """Ищет контекст двоеточия в том же предложении"""
        sentence_tokens = self._get_tokens_in_sentence(tokens, sentence_id)
        
        # Ищем двоеточие в том же предложении
        colon_idx = None
        for i, token in enumerate(sentence_tokens):
            if token.get('text') == ':':
                colon_idx = i
                break
        
        if colon_idx is None:
            return None
        
        # Ищем существительные перед двоеточием в том же падеже, что и прилагательное
        adjective_feats = adjective.get('feats', {})
        adjective_case = adjective_feats.get('Case', '')
        
        matching_nouns = []
        for i in range(colon_idx - 1, -1, -1):
            token = sentence_tokens[i]
            if token.get('pos') == 'NOUN':
                token_feats = token.get('feats', {})
                token_case = token_feats.get('Case', '')
                
                # Проверяем совпадение падежа и числа
                # Если прилагательное в именительном, проверяем и винительный падеж существительного
                # Если прилагательное в винительном, проверяем и именительный падеж существительного
                case_match = False
                if adjective_case == 'Nom':
                    # Прилагательное в именительном - проверяем именительный или винительный существительного
                    case_match = token_case in ['Nom', 'Acc']
                elif adjective_case == 'Acc':
                    # Прилагательное в винительном - проверяем именительный или винительный существительного
                    case_match = token_case in ['Nom', 'Acc']
                else:
                    # Для других падежей проверяем точное совпадение
                    case_match = token_case == adjective_case
                
                if case_match:
                    matching_nouns.append((i, token))
        
        if not matching_nouns:
            return None
        
        # Выбираем ближайшее к двоеточию существительное
        closest_noun_idx, closest_noun = min(matching_nouns, key=lambda x: colon_idx - x[0])
        
        # Находим глагол для этого существительного
        verb = self._find_verb_by_head(sentence_tokens, closest_noun)
        
        if not verb:
            return None
        
        # Находим nmod связи
        nmod_nouns = self._find_nmod_nouns(sentence_tokens, closest_noun)
        
        return {
            'verb': verb,
            'noun': closest_noun,
            'nmod_nouns': nmod_nouns,
            'sentence_tokens': sentence_tokens
        }
    
    def _find_verb_by_head(self, sentence_tokens: List[Dict], noun: Dict) -> Optional[Dict]:
        """Находит глагол для существительного по head"""
        spacy_head = noun.get('spacy_head')
        if spacy_head is None:
            return None
        
        # Ищем токен с spacy_local_index равным spacy_head
        for token in sentence_tokens:
            if token.get('spacy_local_index') == spacy_head and token.get('pos') == 'VERB':
                return token
        return None
    
    def _find_nmod_nouns(self, sentence_tokens: List[Dict], noun: Dict) -> List[Dict]:
        """Находит существительные с nmod связью"""
        nmod_nouns = []
        noun_spacy_local_index = noun.get('spacy_local_index')
        
        for token in sentence_tokens:
            if (token.get('pos') == 'NOUN' and 
                token.get('spacy_head') == noun_spacy_local_index and 
                token.get('spacy_dep') == 'nmod'):
                nmod_nouns.append(token)
        
        return nmod_nouns
    
    def _get_replacement_token_indices(self, dash_token_idx: int, tokens: List[Dict], right_text: str) -> List[int]:
        """Определяет индексы токенов, которые нужно заменить"""
        indices = [dash_token_idx]  # Начинаем с тире
        
        # Добавляем токены справа от тире до следующего знака препинания
        for i in range(dash_token_idx + 1, len(tokens)):
            token = tokens[i]
            pos = token.get('pos', '')
            
            if pos in ['PUNCT', 'SYM']:
                break
                
            indices.append(i)
        
        return indices
    
    def _create_adjective_replacement(self, context: Dict, adjective: Dict, right_text: str, dash_token_idx: int, tokens: List[Dict]) -> Dict:
        """Создает замену тире прилагательным"""
        verb = context['verb']
        noun = context['noun']
        nmod_nouns = context['nmod_nouns']
        
        # Создаем согласованную фразу
        replacement_phrase = self.morphology_helper.create_replacement_phrase(
            verb=verb.get('text', ''),
            adjective=adjective.get('text', ''),
            noun=noun.get('text', ''),
            adjective_features=adjective.get('feats', {}),
            nmod_nouns=[nmod.get('text', '') for nmod in nmod_nouns]
        )
        
        # Определяем индексы токенов для замены
        token_indices = self._get_replacement_token_indices(dash_token_idx, tokens, right_text)
        
        return {
            "type": "adjective_replacement",
            "text": f"— {right_text}",
            "replacement": replacement_phrase,
            "needs_llm_resolution": False,
            "description": f"Замена тире прилагательным '{adjective.get('text', '')}'",
            "dash_position": tokens[dash_token_idx].get('start', 0),
            "token_indices": token_indices
        }

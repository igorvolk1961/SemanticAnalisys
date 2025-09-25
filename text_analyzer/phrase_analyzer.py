import pymorphy2

class PhraseAnalyzer:
    def __init__(self, data_path: str = 'data/'):
        # Используем общий экземпляр из ModelManager
        from src.text_analyzer.model_manager import ModelManager
        model_manager = ModelManager()
        self.morph_analyzer = model_manager.get_morphological_analyzer(data_path)
        self.morph = self.morph_analyzer.pymorph
        
        # Кэш для лемм, чтобы избежать повторных вызовов pymorphy
        self.lemma_cache = {}

    def _get_lemma(self, token_text: str) -> str:
        """
        Получает лемму токена с кэшированием
        """
        if token_text in self.lemma_cache:
            return self.lemma_cache[token_text]
        
        parsed = self.morph.parse(token_text)
        if parsed:
            lemma = parsed[0].normal_form
            self.lemma_cache[token_text] = lemma
            return lemma
        return token_text

    def extract_phrases(self, text: str):
        """
        Извлекает фразы из текста (заглушка)
        """
        return text
    
    def normalize_entity(self, text: str, main_word: str = None) -> str:
        """
        Нормализует текст сущности по алгоритму:
        1. Главное слово - корневое существительное, вокруг которого собирается фраза
        2. Определяем его падеж, число, род
        3. Приводим его в единственное число, именительный падеж
        4. Связанные с ним предлоги удаляем
        5. Связанные с ним прилагательные и местоимения приводим в единственное число, именительный падеж, род как у главного слова
        6. Связанные с главным словом дополнения оставляем без изменения
        """
        try:
            words = text.split()
            if not words:
                return text
            
            # 1. Находим главное слово
            main_word_idx = -1
            main_word_parse = None
            
            if main_word:
                # Если главное слово передано, ищем его
                for i, word in enumerate(words):
                    if word.lower() == main_word.lower():
                        # Используем кэшированный метод
                        word_lemma = self._get_lemma(word)
                        parsed = self.morph.parse(word)
                        for parse in parsed:
                            if 'NOUN' in parse.tag or 'PROPN' in parse.tag:
                                main_word_idx = i
                                main_word_parse = parse
                                break
                        if main_word_idx != -1:
                            break
            
            if main_word_idx == -1:
                # Если главное слово не найдено, ищем последнее существительное
                for i, word in enumerate(words):
                    # Используем кэшированный метод
                    word_lemma = self._get_lemma(word)
                    parsed = self.morph.parse(word)
                    for parse in parsed:
                        if 'NOUN' in parse.tag or 'PROPN' in parse.tag:
                            main_word_idx = i
                            main_word_parse = parse
                            break
                    if main_word_idx != -1:
                        break
            
            if main_word_idx == -1:
                return text  # Не нашли главное слово
            
            # 2. Определяем характеристики главного слова
            main_gender = main_word_parse.tag.gender
            main_number = main_word_parse.tag.number
            main_case = main_word_parse.tag.case
            
            # 3. Приводим главное слово в именительный падеж, единственное число
            normalized_main = main_word_parse.inflect({'nomn', 'sing'})
            if not normalized_main:
                normalized_main = main_word_parse
            
            normalized_words = []
            
            # Обрабатываем все слова
            for i, word in enumerate(words):
                if i == main_word_idx:
                    # Главное слово
                    normalized_words.append(normalized_main.word)
                else:
                    # Остальные слова
                    # Используем кэшированный метод
                    word_lemma = self._get_lemma(word)
                    parsed = self.morph.parse(word)
                    if not parsed:
                        normalized_words.append(word)
                        continue
                    
                    # 4. Удаляем предлоги
                    if any('PREP' in parse.tag for parse in parsed):
                        continue
                    
                    # 5. Приводим прилагательные и местоимения к именительному падежу, единственному числу
                    # с родом главного слова
                    for parse in parsed:
                        if any(pos in parse.tag for pos in ['ADJF', 'ADJS', 'NPRO']):
                            # Прилагательные и местоимения
                            inflect_grammemes = {'nomn', 'sing'}
                            if main_gender:
                                inflect_grammemes.add(main_gender)
                            
                            normalized = parse.inflect(inflect_grammemes)
                            if normalized:
                                normalized_words.append(normalized.word)
                                break
                    else:
                        # 6. Остальные слова оставляем без изменения
                        normalized_words.append(word)
            
            return ' '.join(normalized_words)
        except Exception:
            return text
    
    def normalize_action(self, text: str) -> str:
        """
        Нормализует текст действия с помощью pymorphy2
        Возвращает нормализованную форму или исходный текст
        """
        try:
            # Для действий используем pymorphy2 напрямую
            # pyphrasy не поддерживает глаголы
            words = text.split()
            normalized_words = []
            
            for word in words:
                # Используем кэшированный метод
                word_lemma = self._get_lemma(word)
                parsed = self.morph.parse(word)
                if parsed:
                    # Ищем глагольную форму
                    for parse in parsed:
                        if 'VERB' in parse.tag:
                            # Приводим к инфинитиву
                            infinitive = parse.normal_form
                            normalized_words.append(infinitive)
                            break
                    else:
                        # Если не нашли глагол, оставляем как есть
                        normalized_words.append(word)
                else:
                    normalized_words.append(word)
            
            return ' '.join(normalized_words)
        except Exception:
            return text

    def normalize_phrase(self, phrase: str) -> str:
        """Нормализация фразы"""
        tokens = phrase.split()
        normalized_tokens = []
        
        for token in tokens:
            # Используем кэшированный метод
            token_lemma = self._get_lemma(token)
            parsed = self.morph.parse(token)
            if parsed:
                for parse in parsed:
                    if 'NOUN' in parse.tag:
                        normalized = parse.inflect({'nomn', 'sing'})
                        if normalized:
                            normalized_tokens.append(normalized.word)
                            break
                else:
                    normalized_tokens.append(token)
            else:
                normalized_tokens.append(token)
        
        return ' '.join(normalized_tokens) 
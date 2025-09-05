"""
Простая реализация Slovnet бэкенда для лингвистического анализа.
"""

from loguru import logger


class SlovnetResponse:
    """Объект ответа от Slovnet с результатами морфологического и синтаксического анализа"""
    
    def __init__(self, morph_markup, syntax_markup, sentences=None):
        self.morph_markup = morph_markup
        self.syntax_markup = syntax_markup
        self.sentences = sentences or []


class SimpleSlovnetBackend:
    """Простая реализация SlovnetBackend для локального анализа текста"""
    
    def __init__(self, logging_config: dict, model_config: dict):
        self.model_config = model_config
        self.morph_model = None
        self.syntax_model = None
        self._init_models()
    
    def _init_models(self):
        """Инициализация локальных моделей Slovnet"""
        try:
            from slovnet import Morph, Syntax
            from navec import Navec
            
            # Загружаем модели из папки models
            navec_path = self.model_config.get('navec_path')
            morph_path = self.model_config.get('morph_path')
            syntax_path = self.model_config.get('syntax_path')
            
            try:
                navec_model = Navec.load(navec_path)
                self.morph_model = Morph.load(morph_path)
                self.morph_model.navec(navec_model)
                self.syntax_model = Syntax.load(syntax_path)
                self.syntax_model.navec(navec_model)
                logger.info("Все Slovnet модели загружены успешно")
            except Exception as e:
                logger.warning(f"Не удалось загрузить встроенные модели Slovnet: {e}")
                self.syntax_model = None
                self.morph_model = None
        except ImportError as e:
            logger.error(f"Slovnet не установлен: {e}")
            self.syntax_model = None
            self.morph_model = None

    async def process_text(self, text: str) -> SlovnetResponse:
        """Обрабатывает текст через локальный Slovnet и возвращает результат анализа"""
        if not self.syntax_model or not self.morph_model:
            error_msg = f"Slovnet модели не инициализированы: syntax_model={self.syntax_model is not None}, morph_model={self.morph_model is not None}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        try:
            # Анализируем текст с помощью razdel
            chunk = []
            sentences = []
            token_counter = 0  # Счетчик токенов для slovnet_id
            from razdel import sentenize, tokenize
            
            for sent in sentenize(text):
                tokens = [_.text for _ in tokenize(sent.text)]
                chunk.append(tokens)
                
                # Создаем список номеров токенов для предложения
                sentence_token_ids = []
                for _ in tokens:
                    sentence_token_ids.append(token_counter)
                    token_counter += 1
                
                # Сохраняем информацию о предложении с номерами токенов
                sentences.append({
                    "text": sent.text,
                    "start": sent.start,
                    "stop": sent.stop,
                    "tokens": sentence_token_ids
                })
            
            # Выполняем синтаксический и морфологический анализ для всех предложений
            syntax_results = list(self.syntax_model.map(chunk))
            morph_results = list(self.morph_model.map(chunk))
            
            # Объединяем результаты всех предложений и добавляем номера токенов
            all_syntax_tokens = []
            all_morph_tokens = []
            token_counter = 0
            
            for syntax_result, morph_result in zip(syntax_results, morph_results):
                if hasattr(syntax_result, 'tokens'):
                    for token in syntax_result.tokens:
                        if isinstance(token, dict):
                            token['token_id'] = token_counter
                        all_syntax_tokens.append(token)
                if hasattr(morph_result, 'tokens'):
                    for token in morph_result.tokens:
                        if isinstance(token, dict):
                            token['token_id'] = token_counter
                        all_morph_tokens.append(token)
                        token_counter += 1
            
            # Передаем списки токенов напрямую
            syntax_markup = all_syntax_tokens
            morph_markup = all_morph_tokens
            
            # Проверяем, что у нас есть токены для анализа
            if not morph_markup or not syntax_markup:
                logger.error(f"Нет токенов для анализа: morph_markup={len(morph_markup) if morph_markup else 0}, syntax_markup={len(syntax_markup) if syntax_markup else 0}")
                raise RuntimeError("Нет токенов для анализа")
            
            # Создаем и возвращаем объект ответа с предложениями от razdel
            response = SlovnetResponse(morph_markup, syntax_markup, sentences)
            return response
            
        except Exception as e:
            logger.error(f"Ошибка анализа Slovnet: {e}")
            # Возвращаем пустую строку вместо исключения, чтобы не прерывать выполнение
            return ""

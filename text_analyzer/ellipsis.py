import re
from typing import Tuple, List, Dict
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import REGEX_PATTERNS, ALLOWED_VERBS, LOCAL_MODEL_CONFIG
from src.backends import OllamaClient
from src.utils.logger import setup_logger
from src.text_analyzer.pymorphy_analyzer import PymorphyAnalyzer
from src.utils.cache import LLMCache
from src.backends.ollama_schemas import SimpleTextResponse

class EllipsisProcessor:
    """Модуль для обработки эллипсисов"""
    
    def __init__(self, llama_server_url: str = None):
        """Инициализация процессора эллипсисов"""
        # Ленивая инициализация LLM клиента
        self.llama_client = None
        self._llm_initialized = False
        self.llama_server_url = llama_server_url
        self.has_dashes = False
        self.logger = setup_logger(__name__)
        
        # Инициализируем pymorphy2 анализатор для лемматизации
        self.pymorphy_analyzer = PymorphyAnalyzer()
        
        # Инициализируем кэш
        self.cache = LLMCache()
        
    def _initialize_llm_client(self):
        """Ленивая инициализация LLM клиента при необходимости"""
        if not self._llm_initialized:
            try:
                self.llama_client = OllamaClient(base_url=self.llama_server_url)
                self._llm_initialized = True
                self.logger.info("LLM клиент для эллипсисов инициализирован")
            except Exception as e:
                self.logger.error(f"Не удалось инициализировать LLM клиент для эллипсисов: {e}")
                raise RuntimeError(f"Критическая ошибка: не удалось инициализировать LLM клиент для эллипсисов: {e}")
        
    def step2_find_dashes(self, text: str) -> bool:
        """
        Шаг 2: Поиск тире с помощью регулярных выражений
        Возвращает True, если найдено тире (не маркеры списков)
        """
        # Поиск тире с пробелами, но не в начале строки или после переноса
        pattern = REGEX_PATTERNS['dash_with_spaces']
        matches = list(re.finditer(pattern, text))
        
        self.has_dashes = len(matches) > 0
        return self.has_dashes
    
    def prepare_text_for_ellipsis(self, text: str) -> str:
        """
        Заменяет тире, подлежащие замене, на метку [ELLIPSIS]
        """
        if not self.has_dashes:
            return text
        
        pattern = REGEX_PATTERNS['dash_with_spaces']
        return re.sub(pattern, ' [ELLIPSIS] ', text)
    
    def step4_process_ellipsis(self, text: str, verbs_list: set, tokens: Dict = None, original_text: str = None) -> Tuple[str, bool, List[str]]:
        """
        Шаг 4: Обработка эллипсисов с помощью LLM
        
        Args:
            text: Текст для обработки (результат кореференций)
            verbs_list: Список глаголов
            tokens: Токены
            original_text: Исходный текст для кэширования (нормализованный)
        """
        if not self.has_dashes:
            return text, True, []
        
        # Используем original_text для кэширования, если он передан
        cache_key = original_text if original_text else text
        
        # Проверяем кэш
        cached_result = self.cache.get_cached_result('ellipsis', cache_key)
        if cached_result:
            self.logger.info("Используем кэшированный результат для эллипсисов")
            return cached_result, True, []
        
        # Инициализируем LLM клиент при необходимости
        self._initialize_llm_client()
        
        self.logger.info("Обрабатываем текст для раскрытия эллипсисов...")
        
        # Важно: всегда начинаем с исходного текста, а не с предыдущего результата
        prepared_text = self.prepare_text_for_ellipsis(text)
        
        # Логируем текст для анализа перед циклом попыток
        self.logger.debug(f"Текст для анализа (эллипсисы): {prepared_text}")
        
        for i in range(LOCAL_MODEL_CONFIG['max_attempts_ellipsis']):
            is_last_attempt = (i + 1) == LOCAL_MODEL_CONFIG['max_attempts_ellipsis']
            self.logger.info(f"Попытка {i+1} из {LOCAL_MODEL_CONFIG['max_attempts_ellipsis']}...")
            
            try:
                processed_text = self.llama_client.process_text_for_ellipsis(prepared_text, schema=SimpleTextResponse)
            except RuntimeError as e:
                # Ошибки подключения - сразу выбрасываем исключение
                if "подключиться" in str(e) or "таймаут" in str(e):
                    self.logger.error(f"Критическая ошибка подключения: {e}")
                    raise RuntimeError(f"Не удалось обработать эллипсисы - ошибка подключения: {e}")
                else:
                    # Другие ошибки - логируем и продолжаем попытки
                    self.logger.warning(f"Ошибка LLM (попытка {i+1}): {e}")
                    if is_last_attempt:
                        raise RuntimeError(f"Не удалось обработать эллипсисы после всех попыток - ошибки LLM: {e}")
                    continue
            
            # Проверяем, что ответ модели не пустой
            if not processed_text or processed_text.strip() == "":
                self.logger.warning(f"Модель вернула пустой ответ (попытка {i+1})")
                if is_last_attempt:
                    self.logger.error("Все попытки обработки эллипсисов не удались")
                    raise RuntimeError("Не удалось обработать эллипсисы после всех попыток - модель возвращает пустые ответы")
                else:
                    self.logger.info("Повторяем попытку...")
                    continue
            
            # Проверяем, что ответ не слишком короткий (возможно, обрезан)
            if len(processed_text) < len(prepared_text) * 0.5:
                self.logger.warning(f"Модель вернула слишком короткий ответ (попытка {i+1}): {len(processed_text)} символов vs {len(prepared_text)} в исходном")
                self.logger.debug(f"Короткий ответ: {processed_text}")
                if is_last_attempt:
                    self.logger.error("Все попытки обработки эллипсисов не удались")
                    raise RuntimeError("Не удалось обработать эллипсисы после всех попыток - модель возвращает обрезанные ответы")
                else:
                    self.logger.info("Повторяем попытку...")
                    continue
            
            # Проверяем, что ответ модели корректный (не содержит JSON структуру)
            if processed_text.startswith('{') and 'input_text' in processed_text:
                self.logger.warning(f"Модель вернула неправильный JSON формат (попытка {i+1}): {processed_text}")
                if is_last_attempt:
                    self.logger.error("Все попытки обработки эллипсисов не удались")
                    raise RuntimeError("Не удалось обработать эллипсисы после всех попыток - модель возвращает некорректный JSON")
                else:
                    self.logger.info("Повторяем попытку...")
                    continue
            
            # Проверяем, что новые слова соответствуют списку разрешенных
            words_ok, unauthorized_words = self.verify_new_verbs(prepared_text, processed_text, tokens)
            
            if words_ok:
                self.logger.info("Обработка эллипсисов завершена успешно.")
                # Сохраняем в кэш
                self.cache.save_result('ellipsis', cache_key, processed_text)
                return processed_text, True, []
            else:
                self.logger.warning(f"Найдены неразрешенные слова: {unauthorized_words}")
                # Логируем полный ответ модели при неудачной верификации
                self.logger.debug(f"Полный ответ модели при неудачной верификации (попытка {i+1}): {processed_text}")
                if is_last_attempt:
                    self.logger.error("Все попытки обработки эллипсисов не удались")
                    raise RuntimeError(f"Не удалось обработать эллипсисы после всех попыток - найдены неразрешенные слова: {unauthorized_words}")
                else:
                    self.logger.info("Повторяем попытку...")
                    continue
        
        # Этот код не должен выполняться, но на всякий случай
        raise RuntimeError("Неожиданная ошибка в обработке эллипсисов")
    
    def verify_lemmas_count(self, original_lemmas: List[str], processed_text: str) -> bool:
        """
        Проверка количества лемм после обработки
        """
        processed_lemmas = self._get_all_lemmas(processed_text)
        return len(original_lemmas) == len(processed_lemmas)
    
    def _get_all_words_from_text(self, text: str) -> List[str]:
        """
        Извлечение всех слов из текста
        """
        words = []
        # Ищем тэги в квадратных скобках [ELLIPSIS]
        bracket_words = re.findall(r'\[([^\]]+)\]', text)
        for word in bracket_words:
            word_clean = word.strip().lower()
            if word_clean:
                words.append(word_clean)
        
        # Ищем все обычные слова
        text_words = text.split()
        for word in text_words:
            word_clean = word.lower().strip('.,!?;:')
            if word_clean and word_clean.isalpha():  # только буквенные слова
                words.append(word_clean)
        
        return words
    
    def _get_verbs_before_last_dash(self, tokens: dict) -> list:
        """
        Возвращает список лемм глаголов до последнего тире (по порядковому номеру токена)
        """
        # Найти последний токен-тире
        dash_token = None
        for token in tokens.values():
            if token['text'] == '-':
                dash_token = token
        if not dash_token:
            return []
        dash_pos = dash_token['position']
        # Все глаголы до последнего тире
        verbs = [
            t['morph']['lemma']
            for t in tokens.values()
            if t['position'] < dash_pos and t['morph']['pos'] == 'VERB'
        ]
        return verbs
    
    def _find_ellipsis_positions(self, text: str) -> List[int]:
        """
        Находит позиции тегов [ELLIPSIS] в тексте
        Возвращает список позиций (индексы слов)
        """
        positions = []
        words = text.split()
        
        for i, word in enumerate(words):
            if word.strip() == '[ELLIPSIS]':
                positions.append(i)
        
        return positions
    
    def _get_words_at_positions(self, text: str, positions: List[int]) -> List[str]:
        """
        Извлекает слова из текста по указанным позициям
        """
        words = text.split()
        result = []
        
        for pos in positions:
            if 0 <= pos < len(words):
                word = words[pos].lower().strip('.,!?;:')
                if word and word.isalpha():
                    result.append(word)
        
        return result
    
    def verify_new_verbs(self, text_before: str, text_after: str, tokens: dict = None) -> tuple:
        """
        Проверка новых слов в обработанном тексте
        Новые слова должны быть либо из разрешенного списка ALLOWED_VERBS, либо уже встречаться в тексте до последнего тире
        """
        # Находим позиции тегов [ELLIPSIS] в исходном тексте
        ellipsis_positions = self._find_ellipsis_positions(text_before)
        self.logger.debug(f"Позиции тегов [ELLIPSIS]: {ellipsis_positions}")
        
        # Извлекаем слова в этих позициях из обработанного текста
        new_words = self._get_words_at_positions(text_after, ellipsis_positions)
        self.logger.debug(f"Новые слова в позициях [ELLIPSIS]: {new_words}")

        # Получаем глаголы из токенов до последнего тире
        verbs_before_last_dash = set(self._get_verbs_before_last_dash(tokens)) if tokens else set()
        self.logger.debug(f"Глаголы до последнего тире: {verbs_before_last_dash}")

        unauthorized_words = []
        for word in new_words:
            # Лемматизируем только новое слово перед проверкой
            lemmatized_word = self._get_lemma(word)
            
            # Проверяем, что лемматизированное слово либо в разрешенном списке, либо уже было в тексте до последнего тире
            if lemmatized_word not in ALLOWED_VERBS and lemmatized_word not in verbs_before_last_dash:
                unauthorized_words.append(word)

        self.logger.debug(f"Неразрешенные слова: {unauthorized_words}")
        self.logger.debug(f"Список разрешенных глаголов: {ALLOWED_VERBS}")

        return len(unauthorized_words) == 0, unauthorized_words
    
    def _get_all_lemmas(self, text: str) -> List[str]:
        """
        Получение всех лемм из текста (упрощенная версия)
        """
        # Простая реализация - можно улучшить
        words = text.split()
        return [word.lower() for word in words if word.isalpha()]
    
    def _get_lemma(self, word: str) -> str:
        """
        Получение леммы слова с помощью PymorphyAnalyzer
        """
        try:
            morph_info = self.pymorphy_analyzer._analyze_token(word)
            if morph_info:
                return morph_info['lemma']
            return word.lower()
        except Exception:
            return word.lower()
    
    def has_dashes(self) -> bool:
        """Проверить, есть ли тире в тексте"""
        return self.has_dashes 
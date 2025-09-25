import re
from typing import List, Dict, Set
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import LOCAL_MODEL_CONFIG
from src.backends import OllamaClient
from src.utils.logger import setup_logger
from src.utils.cache import LLMCache
from src.backends.ollama_schemas import SimpleTextResponse


class CoreferenceProcessor:
    """Модуль для обработки кореференций"""
    
    def __init__(self, llama_server_url: str = None):
        """Инициализация процессора кореференций"""
        # Ленивая инициализация LLM клиента
        self.llama_client = None
        self._llm_initialized = False
        self.llama_server_url = llama_server_url
        self.pronouns = []
        self.logger = setup_logger(__name__)
        
        # Инициализируем кэш
        self.cache = LLMCache()
        
    def _initialize_llm_client(self):
        """Ленивая инициализация LLM клиента при необходимости"""
        if not self._llm_initialized:
            try:
                self.llama_client = OllamaClient(base_url=self.llama_server_url)
                self._llm_initialized = True
                self.logger.info("LLM клиент для кореференций инициализирован")
            except Exception as e:
                self.logger.error(f"Не удалось инициализировать LLM клиент для кореференций: {e}")
                raise RuntimeError(f"Критическая ошибка: не удалось инициализировать LLM клиент для кореференций: {e}")
    
    def set_pronouns(self, pronouns: List[Dict]):
        """Установить список местоимений"""
        self.pronouns = pronouns
    
    def prepare_text_for_coreference(self, text: str) -> str:
        """
        Заменяет местоимения в тексте на метки [PRON:местоимение]
        """
        if not self.pronouns:
            return text

        sorted_pronouns = sorted(self.pronouns, key=lambda x: x['start'])
        
        parts = []
        last_index = 0
        for pron in sorted_pronouns:
            parts.append(text[last_index:pron['start']])
            parts.append(f"[PRON:{pron['token']}]")
            last_index = pron['stop']
        
        parts.append(text[last_index:])

        return "".join(parts)
    
    def step3_process_coreference(self, text: str) -> str:
        """
        Шаг 3: Обработка текста для раскрытия кореференций
        """
        if not self.pronouns:
            return text
        
        # Проверяем кэш
        cached_result = self.cache.get_cached_result('coreference', text)
        if cached_result:
            self.logger.info("Используем кэшированный результат для кореференций")
            return cached_result
        
        # Инициализируем LLM клиент при необходимости
        self._initialize_llm_client()
        
        self.logger.info("Обрабатываем текст для раскрытия кореференций...")
        
        prepared_text = self.prepare_text_for_coreference(text)
        original_pronoun_lemmas = {p['lemma'] for p in self.pronouns}

        # Логируем текст для анализа перед циклом попыток
        self.logger.debug(f"Текст для анализа (кореференции): {prepared_text}")

        for i in range(LOCAL_MODEL_CONFIG['max_attempts_coreference']):
            is_last_attempt = (i + 1) == LOCAL_MODEL_CONFIG['max_attempts_coreference']
            self.logger.info(f"Попытка {i+1} из {LOCAL_MODEL_CONFIG['max_attempts_coreference']}...")
            
            try:
                processed_text = self.llama_client.process_text_for_coreference(prepared_text, schema=SimpleTextResponse)
            except RuntimeError as e:
                # Ошибки подключения - сразу выбрасываем исключение
                if "подключиться" in str(e) or "таймаут" in str(e):
                    self.logger.error(f"Критическая ошибка подключения: {e}")
                    raise RuntimeError(f"Не удалось обработать кореференции - ошибка подключения: {e}")
                else:
                    # Другие ошибки - логируем и продолжаем попытки
                    self.logger.warning(f"Ошибка LLM (попытка {i+1}): {e}")
                    if is_last_attempt:
                        raise RuntimeError(f"Не удалось обработать кореференции после всех попыток - ошибки LLM: {e}")
                    continue

            # Проверяем, что модель не удалила слишком много лемм
            original_lemmas_count = len(self._get_all_lemmas(text))
            processed_lemmas_count = len(self._get_all_lemmas(processed_text))

            if original_lemmas_count > processed_lemmas_count:
                message = f"Модель изменила количество лемм. Было: {original_lemmas_count}, стало: {processed_lemmas_count}."
                # Логируем полный ответ модели при неудачной верификации
                self.logger.debug(f"Полный ответ модели при неудачной верификации (попытка {i+1}): {processed_text}")
                if is_last_attempt:
                    self.logger.error("Все попытки обработки кореференций не удались")
                    raise RuntimeError(f"Не удалось обработать кореференции после всех попыток - {message}")
                else:
                    self.logger.warning(message + " Повторяем попытку.")
                    continue

            # Проверяем, остались ли исходные местоимения в тексте
            processed_lemmas = self._get_lemmas_from_text(processed_text)
            
            remaining_pronouns = original_pronoun_lemmas.intersection(processed_lemmas)

            if not remaining_pronouns:
                 # Проверяем, что текст не был возвращен без изменений (если не было замен)
                 if processed_text.strip() == text.strip():
                     self.logger.warning("Текст не изменился, но местоимения остались. Возвращаем исходный текст.")
                     # Сохраняем в кэш
                     self.cache.save_result('coreference', text, text)
                     return text
                 
                 self.logger.info("Обработка кореференций завершена успешно.")
                 # Сохраняем в кэш
                 self.cache.save_result('coreference', text, processed_text)
                 return processed_text
            else:
                self.logger.warning(f"Остались необработанные местоимения: {remaining_pronouns}")
                # Логируем полный ответ модели при неудачной верификации
                self.logger.debug(f"Полный ответ модели при неудачной верификации (попытка {i+1}): {processed_text}")
                if is_last_attempt:
                    self.logger.error("Все попытки обработки кореференций не удались")
                    raise RuntimeError(f"Не удалось обработать кореференции после всех попыток - остались необработанные местоимения: {remaining_pronouns}")
                else:
                    self.logger.info("Повторяем попытку...")
                    continue
        
        # Этот код не должен выполняться, но на всякий случай
        raise RuntimeError("Неожиданная ошибка в обработке кореференций")
    
    def _get_lemmas_from_text(self, text: str) -> Set[str]:
        """
        Получение лемм из текста (упрощенная версия)
        """
        # Простая реализация - можно улучшить
        words = text.split()
        return {word.lower() for word in words if word.isalpha()}
    
    def _get_all_lemmas(self, text: str) -> List[str]:
        """
        Получение всех лемм из текста (упрощенная версия)
        """
        # Простая реализация - можно улучшить
        words = text.split()
        return [word.lower() for word in words if word.isalpha()] 
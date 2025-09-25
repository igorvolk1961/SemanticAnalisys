from typing import List, Dict, Set, Tuple, Optional
from types import SimpleNamespace
from razdel import sentenize, tokenize
from slovnet import Syntax, Morph
from navec import Navec
import sys
import os
import json
import re
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG
from src.utils.logger import setup_logger
from src.backends.ollama_client import OllamaClient
from src.text_analyzer.model_manager import ModelManager

class BaseRelationsAnalyzer:
    """Базовый класс для анализаторов отношений"""
    
    def __init__(self, data_path: str = 'data/', llama_server_url: Optional[str] = None):
        """Инициализация базового анализатора отношений"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        self.model_manager = ModelManager()
        
        # Инициализация LLM клиента
        self.llm_client = OllamaClient(llama_server_url) if llama_server_url else None
    
    def _find_entity_positions(self, text: str, entities: List[Dict]) -> Dict[str, List[Tuple[int, int]]]:
        """
        Находит позиции сущностей в тексте
        
        Args:
            text: Текст для поиска
            entities: Список сущностей
            
        Returns:
            Словарь {entity_id: [(start, end), ...]}
        """
        positions = {}
        
        for entity in entities:
            entity_id = entity['id']
            entity_text = entity['text']
            positions[entity_id] = []
            
            # Ищем все вхождения текста сущности
            start = 0
            while True:
                pos = text.find(entity_text, start)
                if pos == -1:
                    break
                positions[entity_id].append((pos, pos + len(entity_text)))
                start = pos + 1
        
        return positions
    
    def _find_action_positions(self, text: str, actions: List[Dict]) -> Dict[str, List[Tuple[int, int]]]:
        """
        Находит позиции действий в тексте
        
        Args:
            text: Текст для поиска
            actions: Список действий
            
        Returns:
            Словарь {action_id: [(start, end), ...]}
        """
        positions = {}
        
        for action in actions:
            action_id = action['id']
            action_text = action['text']
            positions[action_id] = []
            
            # Ищем все вхождения текста действия
            start = 0
            while True:
                pos = text.find(action_text, start)
                if pos == -1:
                    break
                positions[action_id].append((pos, pos + len(action_text)))
                start = pos + 1
        
        return positions
    
    def _find_entity_by_token(self, token, entities: List[Dict]) -> Optional[str]:
        """
        Находит сущность по токену
        
        Args:
            token: Токен для поиска
            entities: Список сущностей
            
        Returns:
            ID сущности или None
        """
        token_text = token.text
        
        # Ищем сущности, содержащие этот токен
        for entity in entities:
            entity_id = entity['id']
            entity_text = entity['text']
            
            # Проверяем, содержит ли сущность этот токен
            if token_text in entity_text.split():
                return entity_id
        
        return None
    
    def _find_action_by_token(self, token, actions: List[Dict]) -> Optional[str]:
        """
        Находит действие по токену
        
        Args:
            token: Токен для поиска
            actions: Список действий
            
        Returns:
            ID действия или None
        """
        token_text = token.text
        
        # Ищем действия, содержащие этот токен
        for action in actions:
            action_id = action['id']
            action_text = action['text']
            
            # Проверяем, содержит ли действие этот токен
            if token_text in action_text.split():
                return action_id
        
        return None
    
    def _parse_llm_json_response(self, response: str) -> Optional[Dict]:
        """
        Парсит JSON ответ от LLM
        
        Args:
            response: Ответ от LLM
            
        Returns:
            Распарсенный JSON или None
        """
        try:
            # Извлекаем JSON из ответа
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if not json_match:
                self.logger.warning("Не найден JSON в ответе LLM")
                return None
            
            json_str = json_match.group()
            data = json.loads(json_str)
            return data
            
        except Exception as e:
            self.logger.error(f"Ошибка при парсинге ответа LLM: {e}")
            return None
    
    def _load_prompt_template(self, prompt_filename: str) -> str:
        """
        Загружает шаблон промпта из файла
        
        Args:
            prompt_filename: Имя файла промпта
            
        Returns:
            Содержимое промпта
        """
        prompt_file = os.path.join(self.data_path, '..', 'prompts', prompt_filename)
        try:
            with open(prompt_file, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            self.logger.warning(f"Файл промпта не найден: {prompt_file}")
            return ""
    
    def _prepare_text_for_analysis(self, text: str) -> Tuple[List, List]:
        """
        Подготавливает текст для анализа
        
        Args:
            text: Исходный текст
            
        Returns:
            Кортеж (предложения, токены предложений)
        """
        if not text or not text.strip():
            return [], []
        
        sents = list(sentenize(text))
        sent_texts = [[token.text for token in tokenize(sent.text)] for sent in sents if sent.text]
        
        return sents, sent_texts
    
    def _get_combined_tokens(self, syntax_markup, morph_markup) -> List[SimpleNamespace]:
        """
        Объединяет синтаксические и морфологические токены
        
        Args:
            syntax_markup: Синтаксическая разметка
            morph_markup: Морфологическая разметка
            
        Returns:
            Список объединенных токенов
        """
        combined_tokens = []
        for st, mt in zip(syntax_markup.tokens, morph_markup.tokens):
            combined_tokens.append(SimpleNamespace(
                id=st.id,
                text=st.text,
                head_id=st.head_id,
                rel=st.rel,
                pos=mt.pos,
                feats=mt.feats
            ))
        return combined_tokens
    
    def _build_dependents_dict(self, combined_tokens: List[SimpleNamespace]) -> Dict[int, List]:
        """
        Строит словарь зависимостей токенов
        
        Args:
            combined_tokens: Список объединенных токенов
            
        Returns:
            Словарь зависимостей
        """
        dependents = {i: [] for i in range(len(combined_tokens) + 1)}
        for t in combined_tokens:
            dependents[int(t.head_id)].append(t)
        return dependents 
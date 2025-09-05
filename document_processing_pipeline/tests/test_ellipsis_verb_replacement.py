"""
Тесты для метода замены тире глаголом 'является'/'являются'
"""

import sys
from pathlib import Path
import pytest
from unittest.mock import Mock

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent / "src"))

from stages.fragment_simple_ellipsis import FragmentSimpleEllipsisStage


class TestEllipsisVerbReplacement:
    """Тесты для замены тире глаголом"""
    
    def setup_method(self):
        """Настройка перед каждым тестом"""
        self.stage = FragmentSimpleEllipsisStage()
    
    def create_mock_token(self, text: str, pos: str, feats: dict = None, start: int = 0, end: int = 0) -> dict:
        """Создать мок-токен для тестирования"""
        return {
            'text': text,
            'spacy_pos': pos,
            'feats': feats or {},
            'start': start,
            'end': end,
            'token_id': 0
        }
    
    def test_verb_replacement_singular_noun(self):
        """Тест замены тире глаголом 'является' для единственного числа"""
        # Подготовка данных: "Кот — животное"
        tokens = [
            self.create_mock_token("Кот", "NOUN", {"Case": "Nom", "Number": "Sing"}, 0, 3),
            self.create_mock_token(" ", "SPACE", {}, 3, 4),
            self.create_mock_token("—", "PUNCT", {}, 4, 5),
            self.create_mock_token(" ", "SPACE", {}, 5, 6),
            self.create_mock_token("животное", "NOUN", {"Case": "Nom", "Number": "Sing"}, 6, 14),
            self.create_mock_token(".", "PUNCT", {}, 14, 15)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 2)  # индекс тире
        
        # Проверки
        assert result is not None
        assert result["type"] == "verb_replacement"
        assert result["replacement"] == "является"
        assert result["confidence"] == 0.8
        assert result["needs_llm_resolution"] == False
        assert "является" in result["description"]
    
    def test_verb_replacement_plural_noun(self):
        """Тест замены тире глаголом 'являются' для множественного числа"""
        # Подготовка данных: "Коты — животные"
        tokens = [
            self.create_mock_token("Коты", "NOUN", {"Case": "Nom", "Number": "Plur"}, 0, 4),
            self.create_mock_token(" ", "SPACE", {}, 4, 5),
            self.create_mock_token("—", "PUNCT", {}, 5, 6),
            self.create_mock_token(" ", "SPACE", {}, 6, 7),
            self.create_mock_token("животные", "NOUN", {"Case": "Nom", "Number": "Plur"}, 7, 15),
            self.create_mock_token(".", "PUNCT", {}, 15, 16)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 2)  # индекс тире
        
        # Проверки
        assert result is not None
        assert result["type"] == "verb_replacement"
        assert result["replacement"] == "являются"
        assert result["confidence"] == 0.8
        assert result["needs_llm_resolution"] == False
        assert "являются" in result["description"]
    
    def test_no_replacement_with_verbs_left(self):
        """Тест: нет замены, если слева есть глагол"""
        # Подготовка данных: "Кот бегает — животное"
        tokens = [
            self.create_mock_token("Кот", "NOUN", {"Case": "Nom", "Number": "Sing"}, 0, 3),
            self.create_mock_token(" ", "SPACE", {}, 3, 4),
            self.create_mock_token("бегает", "VERB", {}, 4, 10),
            self.create_mock_token(" ", "SPACE", {}, 10, 11),
            self.create_mock_token("—", "PUNCT", {}, 11, 12),
            self.create_mock_token(" ", "SPACE", {}, 12, 13),
            self.create_mock_token("животное", "NOUN", {"Case": "Nom", "Number": "Sing"}, 13, 21),
            self.create_mock_token(".", "PUNCT", {}, 21, 22)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 4)  # индекс тире
        
        # Проверки
        assert result is None
    
    def test_no_replacement_with_verbs_right(self):
        """Тест: нет замены, если справа есть глагол"""
        # Подготовка данных: "Кот — бегает животное"
        tokens = [
            self.create_mock_token("Кот", "NOUN", {"Case": "Nom", "Number": "Sing"}, 0, 3),
            self.create_mock_token(" ", "SPACE", {}, 3, 4),
            self.create_mock_token("—", "PUNCT", {}, 4, 5),
            self.create_mock_token(" ", "SPACE", {}, 5, 6),
            self.create_mock_token("бегает", "VERB", {}, 6, 12),
            self.create_mock_token(" ", "SPACE", {}, 12, 13),
            self.create_mock_token("животное", "NOUN", {"Case": "Nom", "Number": "Sing"}, 13, 21),
            self.create_mock_token(".", "PUNCT", {}, 21, 22)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 2)  # индекс тире
        
        # Проверки
        assert result is None
    
    def test_no_replacement_no_nouns_left(self):
        """Тест: нет замены, если слева нет существительных"""
        # Подготовка данных: "Быстро — животное"
        tokens = [
            self.create_mock_token("Быстро", "ADV", {}, 0, 6),
            self.create_mock_token(" ", "SPACE", {}, 6, 7),
            self.create_mock_token("—", "PUNCT", {}, 7, 8),
            self.create_mock_token(" ", "SPACE", {}, 8, 9),
            self.create_mock_token("животное", "NOUN", {"Case": "Nom", "Number": "Sing"}, 9, 17),
            self.create_mock_token(".", "PUNCT", {}, 17, 18)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 2)  # индекс тире
        
        # Проверки
        assert result is None
    
    def test_no_replacement_no_nouns_right(self):
        """Тест: нет замены, если справа нет существительных"""
        # Подготовка данных: "Кот — быстро"
        tokens = [
            self.create_mock_token("Кот", "NOUN", {"Case": "Nom", "Number": "Sing"}, 0, 3),
            self.create_mock_token(" ", "SPACE", {}, 3, 4),
            self.create_mock_token("—", "PUNCT", {}, 4, 5),
            self.create_mock_token(" ", "SPACE", {}, 5, 6),
            self.create_mock_token("быстро", "ADV", {}, 6, 12),
            self.create_mock_token(".", "PUNCT", {}, 12, 13)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 2)  # индекс тире
        
        # Проверки
        assert result is None
    
    def test_no_replacement_multiple_nouns_right(self):
        """Тест: нет замены, если справа несколько существительных"""
        # Подготовка данных: "Кот — животное друг"
        tokens = [
            self.create_mock_token("Кот", "NOUN", {"Case": "Nom", "Number": "Sing"}, 0, 3),
            self.create_mock_token(" ", "SPACE", {}, 3, 4),
            self.create_mock_token("—", "PUNCT", {}, 4, 5),
            self.create_mock_token(" ", "SPACE", {}, 5, 6),
            self.create_mock_token("животное", "NOUN", {"Case": "Nom", "Number": "Sing"}, 6, 14),
            self.create_mock_token(" ", "SPACE", {}, 14, 15),
            self.create_mock_token("друг", "NOUN", {"Case": "Nom", "Number": "Sing"}, 15, 19),
            self.create_mock_token(".", "PUNCT", {}, 19, 20)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 2)  # индекс тире
        
        # Проверки
        assert result is None
    
    def test_no_replacement_not_nominative_case(self):
        """Тест: нет замены, если существительные не в именительном падеже"""
        # Подготовка данных: "Кота — животного" (родительный падеж)
        tokens = [
            self.create_mock_token("Кота", "NOUN", {"Case": "Gen", "Number": "Sing"}, 0, 4),
            self.create_mock_token(" ", "SPACE", {}, 4, 5),
            self.create_mock_token("—", "PUNCT", {}, 5, 6),
            self.create_mock_token(" ", "SPACE", {}, 6, 7),
            self.create_mock_token("животного", "NOUN", {"Case": "Gen", "Number": "Sing"}, 7, 16),
            self.create_mock_token(".", "PUNCT", {}, 16, 17)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 2)  # индекс тире
        
        # Проверки
        assert result is None
    
    def test_replacement_with_adjectives(self):
        """Тест: замена работает с прилагательными в тексте"""
        # Подготовка данных: "Красный кот — красивое животное"
        tokens = [
            self.create_mock_token("Красный", "ADJ", {"Case": "Nom", "Number": "Sing"}, 0, 7),
            self.create_mock_token(" ", "SPACE", {}, 7, 8),
            self.create_mock_token("кот", "NOUN", {"Case": "Nom", "Number": "Sing"}, 8, 11),
            self.create_mock_token(" ", "SPACE", {}, 11, 12),
            self.create_mock_token("—", "PUNCT", {}, 12, 13),
            self.create_mock_token(" ", "SPACE", {}, 13, 14),
            self.create_mock_token("красивое", "ADJ", {"Case": "Nom", "Number": "Sing"}, 14, 22),
            self.create_mock_token(" ", "SPACE", {}, 22, 23),
            self.create_mock_token("животное", "NOUN", {"Case": "Nom", "Number": "Sing"}, 23, 31),
            self.create_mock_token(".", "PUNCT", {}, 31, 32)
        ]
        
        # Вызов метода
        result = self.stage._check_verb_replacement_case(tokens, 4)  # индекс тире
        
        # Проверки
        assert result is not None
        assert result["type"] == "verb_replacement"
        assert result["replacement"] == "является"
    
    def test_replacement_stops_at_punctuation(self):
        """Тест: анализ останавливается на знаках препинания"""
        # Подготовка данных: "Кот — животное. Собака — друг."
        tokens = [
            self.create_mock_token("Кот", "NOUN", {"Case": "Nom", "Number": "Sing"}, 0, 3),
            self.create_mock_token(" ", "SPACE", {}, 3, 4),
            self.create_mock_token("—", "PUNCT", {}, 4, 5),
            self.create_mock_token(" ", "SPACE", {}, 5, 6),
            self.create_mock_token("животное", "NOUN", {"Case": "Nom", "Number": "Sing"}, 6, 14),
            self.create_mock_token(".", "PUNCT", {}, 14, 15),
            self.create_mock_token(" ", "SPACE", {}, 15, 16),
            self.create_mock_token("Собака", "NOUN", {"Case": "Nom", "Number": "Sing"}, 16, 22),
            self.create_mock_token(" ", "SPACE", {}, 22, 23),
            self.create_mock_token("—", "PUNCT", {}, 23, 24),
            self.create_mock_token(" ", "SPACE", {}, 24, 25),
            self.create_mock_token("друг", "NOUN", {"Case": "Nom", "Number": "Sing"}, 25, 29),
            self.create_mock_token(".", "PUNCT", {}, 29, 30)
        ]
        
        # Вызов метода для первого тире
        result1 = self.stage._check_verb_replacement_case(tokens, 2)  # индекс первого тире
        
        # Проверки
        assert result1 is not None
        assert result1["replacement"] == "является"
        
        # Вызов метода для второго тире
        result2 = self.stage._check_verb_replacement_case(tokens, 9)  # индекс второго тире
        
        # Проверки
        assert result2 is not None
        assert result2["replacement"] == "является"


if __name__ == "__main__":
    # Запуск тестов
    pytest.main([__file__, "-v"])

"""
Утилиты для морфологического анализа и согласования русских слов с помощью pymorphy2
"""

from typing import Dict, List, Optional, Any
import pymorphy2
from loguru import logger

# Применяем патч для совместимости с Python 3.11+
from .pymorphy_patch import apply_pymorphy_patch
apply_pymorphy_patch()


class MorphologyHelper:
    """Класс для работы с морфологией русских слов"""
    
    def __init__(self):
        """Инициализация pymorphy2"""
        try:
            self.morph = pymorphy2.MorphAnalyzer()
            logger.info("✅ pymorphy2 успешно инициализирован")
        except Exception as e:
            logger.warning(f"⚠️ pymorphy2 недоступен: {e}")
            logger.warning("⚠️ Морфологическое согласование будет работать в упрощенном режиме")
            self.morph = None
    
    def inflect_word(self, word: str, case: str, number: str = None, gender: str = None) -> Optional[str]:
        """
        Согласовать слово по падежу, числу и роду
        
        Args:
            word: Исходное слово
            case: Падеж ('Nom', 'Gen', 'Dat', 'Acc', 'Ins', 'Loc')
            number: Число ('Sing', 'Plur') - опционально
            gender: Род ('Masc', 'Fem', 'Neut') - опционально
            
        Returns:
            Согласованное слово или None при ошибке
        """
        if not self.morph:
            logger.warning("pymorphy2 не инициализирован")
            return word
        
        try:
            # Парсим слово
            parsed = self.morph.parse(word)[0]
            
            # Преобразуем граммемы в формат pymorphy2
            pymorphy_grammemes = []
            
            # Преобразуем падеж
            if case:
                case_mapping = {
                    'Nom': 'nomn',  # именительный
                    'Gen': 'gent',  # родительный
                    'Dat': 'datv',  # дательный
                    'Acc': 'accs',  # винительный
                    'Ins': 'ablt',  # творительный
                    'Loc': 'loct'   # предложный
                }
                pymorphy_case = case_mapping.get(case, case.lower())
                pymorphy_grammemes.append(pymorphy_case)
            
            # Преобразуем число
            if number:
                number_mapping = {
                    'Sing': 'sing',  # единственное
                    'Plur': 'plur'   # множественное
                }
                pymorphy_number = number_mapping.get(number)
                if pymorphy_number:
                    pymorphy_grammemes.append(pymorphy_number)
            
            # Преобразуем род
            if gender:
                gender_mapping = {
                    'Masc': 'masc',  # мужской
                    'Fem': 'femn',   # женский
                    'Neut': 'neut'   # средний
                }
                pymorphy_gender = gender_mapping.get(gender)
                if pymorphy_gender:
                    pymorphy_grammemes.append(pymorphy_gender)
            
            # Согласовываем слово
            inflected = parsed.inflect(set(pymorphy_grammemes))
            if inflected:
                return inflected.word
            else:
                logger.warning(f"Не удалось согласовать слово '{word}' по признакам: {pymorphy_grammemes}")
                return word
                
        except Exception as e:
            logger.error(f"Ошибка при согласовании слова '{word}': {e}")
            return word
    
    def get_word_features(self, word: str) -> Dict[str, str]:
        """
        Получить морфологические признаки слова
        
        Args:
            word: Слово для анализа
            
        Returns:
            Словарь с морфологическими признаками
        """
        if not self.morph:
            return {}
        
        try:
            parsed = self.morph.parse(word)[0]
            tag = parsed.tag
            
            features = {}
            if tag.case:
                features['Case'] = tag.case
            if tag.number:
                features['Number'] = tag.number
            if tag.gender:
                features['Gender'] = tag.gender
            if tag.animacy:
                features['Animacy'] = tag.animacy
            if tag.pos:
                features['POS'] = tag.POS
            
            return features
            
        except Exception as e:
            logger.error(f"Ошибка при анализе слова '{word}': {e}")
            return {}
    
    def inflect_verb(self, verb: str, number: str, person: str = None) -> Optional[str]:
        """
        Согласовать глагол по числу и лицу
        
        Args:
            verb: Исходный глагол
            number: Число ('Sing', 'Plur')
            person: Лицо ('1', '2', '3') - опционально
            
        Returns:
            Согласованный глагол или None при ошибке
        """
        if not self.morph:
            logger.warning("pymorphy2 не инициализирован")
            return verb
        
        try:
            parsed = self.morph.parse(verb)[0]
            
            # Преобразуем граммемы в формат pymorphy2
            pymorphy_grammemes = []
            
            # Преобразуем число
            number_mapping = {
                'Sing': 'sing',  # единственное
                'Plur': 'plur'   # множественное
            }
            pymorphy_number = number_mapping.get(number)
            if pymorphy_number:
                pymorphy_grammemes.append(pymorphy_number)
            
            # Преобразуем лицо
            if person:
                person_mapping = {
                    '1': '1per',  # 1-е лицо
                    '2': '2per',  # 2-е лицо
                    '3': '3per'   # 3-е лицо
                }
                pymorphy_person = person_mapping.get(person)
                if pymorphy_person:
                    pymorphy_grammemes.append(pymorphy_person)
            
            # Согласовываем глагол
            inflected = parsed.inflect(set(pymorphy_grammemes))
            if inflected:
                return inflected.word
            else:
                logger.warning(f"Не удалось согласовать глагол '{verb}' по признакам: {pymorphy_grammemes}")
                return verb
                
        except Exception as e:
            logger.error(f"Ошибка при согласовании глагола '{verb}': {e}")
            return verb
    
    def create_replacement_phrase(self, 
                                verb: str, 
                                adjective: str, 
                                noun: str, 
                                adjective_features: Dict[str, str],
                                nmod_nouns: List[str] = None) -> str:
        """
        Создать фразу замены с правильным согласованием
        
        Args:
            verb: Глагол
            adjective: Прилагательное
            noun: Существительное
            adjective_features: Морфологические признаки прилагательного
            nmod_nouns: Список существительных с связью nmod
            
        Returns:
            Согласованная фраза
        """
        if not self.morph:
            return f"{verb} {adjective} {noun}"
        
        try:
            # Получаем признаки прилагательного
            adj_case = adjective_features.get('Case', 'Nom')
            adj_number = adjective_features.get('Number', 'Sing')
            adj_gender = adjective_features.get('Gender', 'Masc')
            
            # Согласовываем глагол по числу прилагательного
            inflected_verb = self.inflect_verb(verb, adj_number)
            if not inflected_verb:
                inflected_verb = verb
            
            # Согласовываем прилагательное (оно уже в нужной форме)
            # Согласовываем существительное по падежу и числу прилагательного
            inflected_noun = self.inflect_word(noun, adj_case, adj_number, adj_gender)
            if not inflected_noun:
                inflected_noun = noun
            
            # Собираем фразу
            phrase_parts = [inflected_verb, adjective, inflected_noun]
            
            # Добавляем nmod существительные, если есть (без согласования)
            if nmod_nouns:
                phrase_parts.extend(nmod_nouns)
            
            return ' '.join(phrase_parts)
            
        except Exception as e:
            logger.error(f"Ошибка при создании фразы замены: {e}")
            return f"{verb} {adjective} {noun}"


# Глобальный экземпляр для использования в других модулях
morphology_helper = MorphologyHelper()

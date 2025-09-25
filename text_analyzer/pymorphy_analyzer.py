import re
from typing import List, Dict, Set, Tuple
from razdel import sentenize, tokenize
import pymorphy2
from src.utils.logger import setup_logger

class PymorphyAnalyzer:
    """Модуль для морфологического анализа текста с использованием pymorphy2"""
    
    def __init__(self):
        """Инициализация анализатора pymorphy2"""
        self.pymorph = pymorphy2.MorphAnalyzer()
        self.logger = setup_logger(__name__)
        
        # Результаты анализа
        self.verbs_list = set()
        self.pronouns = []
        self.morphological_data = []
        
    def analyze_text(self, text: str) -> Dict:
        """
        Полный морфологический анализ текста с помощью pymorphy2
        
        Args:
            text: Исходный текст
            
        Returns:
            Словарь с результатами анализа
        """
        self.logger.info("Начинаем морфологический анализ с pymorphy2...")
        
        # Очищаем предыдущие результаты
        self.verbs_list = set()
        self.pronouns = []
        self.morphological_data = []
        
        # Токенизация текста
        tokens = []
        for sent in sentenize(text):
            sent_tokens = [_.text for _ in tokenize(sent.text)]
            tokens.extend(sent_tokens)
        
        # Анализ каждого токена
        for token in tokens:
            # Пропускаем пунктуацию и короткие токены
            if not re.match(r'[а-яё]', token.lower()) or len(token) < 2:
                continue
                
            morph_info = self._analyze_token(token)
            if morph_info:
                self.morphological_data.append(morph_info)
                
                # Собираем глаголы
                if morph_info['pos'] == 'VERB':
                    self.verbs_list.add(morph_info['lemma'])
                
                # Собираем местоимения
                if morph_info['pos'] == 'PRON':
                    self.pronouns.append({
                        'token': token,
                        'lemma': morph_info['lemma'],
                        'pos': morph_info['pos'],
                        'features': morph_info['features']
                    })
        
        result = {
            'verbs_list': list(self.verbs_list),
            'pronouns': self.pronouns,
            'morphological_data': self.morphological_data,
            'total_tokens': len(tokens),
            'analyzed_tokens': len(self.morphological_data)
        }
        
        self.logger.info(f"Морфологический анализ завершен. Найдено глаголов: {len(self.verbs_list)}, местоимений: {len(self.pronouns)}")
        return result
    
    def _analyze_token(self, token: str) -> Dict:
        """
        Анализ отдельного токена
        
        Args:
            token: Токен для анализа
            
        Returns:
            Словарь с морфологической информацией
        """
        try:
            parsed = self.pymorph.parse(token)
            if not parsed:
                return None
            
            parse = parsed[0]  # берем первый разбор
            tag = parse.tag
            
            # Извлекаем грамматические признаки
            features = {}
            if hasattr(tag, 'case') and tag.case:
                features['case'] = str(tag.case)
            if hasattr(tag, 'number') and tag.number:
                features['number'] = str(tag.number)
            if hasattr(tag, 'gender') and tag.gender:
                features['gender'] = str(tag.gender)
            if hasattr(tag, 'tense') and tag.tense:
                features['tense'] = str(tag.tense)
            if hasattr(tag, 'person') and tag.person:
                features['person'] = str(tag.person)
            if hasattr(tag, 'mood') and tag.mood:
                features['mood'] = str(tag.mood)
            if hasattr(tag, 'voice') and tag.voice:
                features['voice'] = str(tag.voice)
            if hasattr(tag, 'aspect') and tag.aspect:
                features['aspect'] = str(tag.aspect)
            
            return {
                'token': token,
                'lemma': parse.normal_form,
                'pos': str(tag.POS),
                'features': features,
                'tag': str(tag),
                'score': parse.score if hasattr(parse, 'score') else 1.0
            }
            
        except Exception as e:
            self.logger.warning(f"Ошибка при анализе токена '{token}': {e}")
            return {
                'token': token,
                'lemma': token.lower(),
                'pos': 'UNKNOWN',
                'features': {},
                'tag': 'UNKNOWN',
                'score': 0.0
            }
    
    def get_verbs_list(self) -> Set[str]:
        """Получить список глаголов"""
        return self.verbs_list
    
    def get_pronouns(self) -> List[Dict]:
        """Получить список местоимений"""
        return self.pronouns
    
    def get_morphological_data(self) -> List[Dict]:
        """Получить полные морфологические данные"""
        return self.morphological_data
    
    def compare_with_slovnet(self, slovnet_result: Dict) -> Dict:
        """
        Сравнение результатов pymorphy2 с slovnet
        
        Args:
            slovnet_result: Результаты анализа slovnet
            
        Returns:
            Словарь с результатами сравнения
        """
        self.logger.info("Сравниваем результаты pymorphy2 и slovnet...")
        
        comparison = {
            'total_tokens_pymorphy': len(self.morphological_data),
            'total_tokens_slovnet': len(slovnet_result.get('morphological_data', [])),
            'verbs_pymorphy': len(self.verbs_list),
            'verbs_slovnet': len(slovnet_result.get('verbs_list', [])),
            'pronouns_pymorphy': len(self.pronouns),
            'pronouns_slovnet': len(slovnet_result.get('pronouns', [])),
            'differences': [],
            'agreements': [],
            'pymorphy_only': [],
            'slovnet_only': []
        }
        
        # Создаем словари для быстрого поиска
        pymorphy_tokens = {item['token']: item for item in self.morphological_data}
        slovnet_tokens = {item['token']: item for item in slovnet_result.get('morphological_data', [])}
        
        # Сравниваем токены
        all_tokens = set(pymorphy_tokens.keys()) | set(slovnet_tokens.keys())
        
        for token in all_tokens:
            pymorphy_info = pymorphy_tokens.get(token)
            slovnet_info = slovnet_tokens.get(token)
            
            if pymorphy_info and slovnet_info:
                # Токен найден в обоих анализаторах
                if pymorphy_info['pos'] == slovnet_info['pos'] and pymorphy_info['lemma'] == slovnet_info['lemma']:
                    comparison['agreements'].append({
                        'token': token,
                        'pos': pymorphy_info['pos'],
                        'lemma': pymorphy_info['lemma']
                    })
                else:
                    comparison['differences'].append({
                        'token': token,
                        'pymorphy': {
                            'pos': pymorphy_info['pos'],
                            'lemma': pymorphy_info['lemma']
                        },
                        'slovnet': {
                            'pos': slovnet_info['pos'],
                            'lemma': slovnet_info['lemma']
                        }
                    })
            elif pymorphy_info:
                # Токен найден только в pymorphy2
                comparison['pymorphy_only'].append({
                    'token': token,
                    'pos': pymorphy_info['pos'],
                    'lemma': pymorphy_info['lemma']
                })
            else:
                # Токен найден только в slovnet
                comparison['slovnet_only'].append({
                    'token': token,
                    'pos': slovnet_info['pos'],
                    'lemma': slovnet_info['lemma']
                })
        
        # Логируем результаты сравнения
        self.logger.info(f"Сравнение завершено:")
        self.logger.info(f"  - Согласованных токенов: {len(comparison['agreements'])}")
        self.logger.info(f"  - Различающихся токенов: {len(comparison['differences'])}")
        self.logger.info(f"  - Только в pymorphy2: {len(comparison['pymorphy_only'])}")
        self.logger.info(f"  - Только в slovnet: {len(comparison['slovnet_only'])}")
        
        # Выводим детали различий для отладки
        if comparison['differences']:
            self.logger.debug("Детали различий:")
            for diff in comparison['differences'][:10]:  # Показываем первые 10
                self.logger.debug(f"  '{diff['token']}': pymorphy({diff['pymorphy']['pos']}, {diff['pymorphy']['lemma']}) vs slovnet({diff['slovnet']['pos']}, {diff['slovnet']['lemma']})")
        
        return comparison 
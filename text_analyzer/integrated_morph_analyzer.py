import re
from typing import List, Dict, Set, Tuple, Optional
from razdel import sentenize, tokenize
import pymorphy2
from slovnet import Morph
from navec import Navec
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config import MODELS_CONFIG
from src.utils.logger import setup_logger
from src.text_analyzer.model_manager import ModelManager

class IntegratedMorphAnalyzer:
    """Интегрированный морфологический анализатор, объединяющий slovnet и pymorphy2"""
    
    def __init__(self, data_path: str = 'data/', pymorph_analyzer=None):
        """Инициализация интегрированного анализатора"""
        self.data_path = data_path
        self.logger = setup_logger(__name__)
        
        # Используем переданный pymorphy2 или создаём новый
        if pymorph_analyzer is None:
            self.pymorph = pymorphy2.MorphAnalyzer()
        else:
            self.pymorph = pymorph_analyzer
        
        # Загрузка моделей slovnet
        self.model_manager = ModelManager()
        
        # Результаты анализа
        self.verbs_list = set()
        self.pronouns = []
        self.integrated_morph_data = []
        
        # Маппинг частей речи между анализаторами
        # slovnet использует универсальные POS теги, pymorphy2 - русские
        self.pos_mapping = {
            # slovnet -> pymorphy2
            'NOUN': 'NOUN',      # существительное
            'PROPN': 'PROPN',    # имя собственное
            'VERB': 'VERB',      # глагол
            'ADJ': 'ADJF',       # прилагательное (полное)
            'ADV': 'ADVB',       # наречие
            'NUM': 'NUMR',       # числительное
            'PRON': 'NPRO',      # местоимение-существительное
            'DET': 'ADJF',       # определитель -> прилагательное
            'ADP': 'PREP',       # предлог
            'CCONJ': 'CONJ',     # сочинительный союз
            'SCONJ': 'CONJ',     # подчинительный союз
            'PART': 'PRCL',      # частица
            'INTJ': 'INTJ',      # междометие
            'PUNCT': 'PNCT',     # пунктуация
            'X': 'LATN'          # иностранное слово
        }
        
    def analyze_text(self, text: str) -> Dict:
        """
        Интегрированный анализ текста с использованием slovnet и pymorphy2
        
        Args:
            text: Исходный текст
            
        Returns:
            Словарь с интегрированными результатами анализа
        """
        self.logger.info("Начинаем интегрированный морфологический анализ...")
        
        # Очищаем предыдущие результаты
        self.verbs_list = set()
        self.pronouns = []
        self.integrated_morph_data = []
        
        # Токенизация текста
        tokens = []
        for sent in sentenize(text):
            sent_tokens = [_.text for _ in tokenize(sent.text)]
            tokens.extend(sent_tokens)
        
        # Анализ slovnet для получения контекстной информации
        slovnet_results = self._analyze_with_slovnet(text)
        
        # Анализ pymorphy2 для получения лемм и вариантов разбора
        pymorphy_results = self._analyze_with_pymorphy(tokens)
        
        # Интеграция результатов
        integrated_results = self._integrate_results(slovnet_results, pymorphy_results)
        
        result = {
            'verbs_list': list(self.verbs_list),
            'pronouns': self.pronouns,
            'integrated_morph_data': self.integrated_morph_data,
            'slovnet_results': slovnet_results,
            'pymorphy_results': pymorphy_results,
            'total_tokens': len(tokens),
            'analyzed_tokens': len(self.integrated_morph_data)
        }
        
        self.logger.info(f"Интегрированный анализ завершен. Найдено глаголов: {len(self.verbs_list)}, местоимений: {len(self.pronouns)}")
        return result
    
    def _analyze_with_slovnet(self, text: str) -> List[Dict]:
        """
        Анализ с помощью slovnet для получения контекстной информации
        
        Args:
            text: Исходный текст
            
        Returns:
            Список результатов анализа slovnet
        """
        slovnet_results = []
        
        # Токенизация по предложениям
        for sent in sentenize(text):
            sent_tokens = list(tokenize(sent.text))
            tokens_text = [_.text for _ in sent_tokens]
            chunk = [tokens_text]
            
            # Морфологический анализ
            morph_markup = next(self.model_manager.get_morph().map(chunk))
            
            for i, token_markup in enumerate(morph_markup.tokens):
                original_token_substring = sent_tokens[i]
                slovnet_results.append({
                    'token': token_markup.text,
                    'pos': token_markup.pos,
                    'features': token_markup.feats,
                    'start': sent.start + original_token_substring.start,
                    'stop': sent.start + original_token_substring.stop,
                    'sentence_id': len(slovnet_results)
                })
        
        return slovnet_results
    
    def _analyze_with_pymorphy(self, tokens: List[str]) -> List[Dict]:
        """
        Анализ с помощью pymorphy2 для получения лемм и вариантов разбора
        
        Args:
            tokens: Список токенов
            
        Returns:
            Список результатов анализа pymorphy2
        """
        pymorphy_results = []
        
        for token in tokens:
            # Пропускаем пунктуацию и короткие токены
            if not re.match(r'[а-яё]', token.lower()) or len(token) < 2:
                continue
            
            parsed = self.pymorph.parse(token)
            if parsed:
                # Сохраняем все варианты разбора
                variants = []
                for parse in parsed:
                    tag = parse.tag
                    features = self._extract_pymorphy_features(tag)
                    
                    variants.append({
                        'lemma': parse.normal_form,
                        'pos': str(tag.POS),
                        'features': features,
                        'tag': str(tag),
                        'score': parse.score if hasattr(parse, 'score') else 1.0
                    })
                
                pymorphy_results.append({
                    'token': token,
                    'variants': variants
                })
        
        return pymorphy_results
    
    def _extract_pymorphy_features(self, tag) -> Dict:
        """
        Извлечение грамматических признаков из pymorphy2
        
        Args:
            tag: Тег pymorphy2
            
        Returns:
            Словарь с грамматическими признаками
        """
        features = {}
        
        # Базовые признаки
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
        
        # Дополнительные признаки
        if hasattr(tag, 'animacy') and tag.animacy:
            features['animacy'] = str(tag.animacy)
        if hasattr(tag, 'degree') and tag.degree:
            features['degree'] = str(tag.degree)
        
        return features
    
    def _integrate_results(self, slovnet_results: List[Dict], pymorphy_results: List[Dict]) -> List[Dict]:
        """
        Интеграция результатов slovnet и pymorphy2
        
        Args:
            slovnet_results: Результаты анализа slovnet
            pymorphy_results: Результаты анализа pymorphy2
            
        Returns:
            Список интегрированных результатов
        """
        integrated_results = []
        
        # Создаем словарь pymorphy результатов для быстрого поиска
        pymorphy_dict = {item['token']: item for item in pymorphy_results}
        
        for slovnet_item in slovnet_results:
            token = slovnet_item['token']
            pymorphy_item = pymorphy_dict.get(token)
            
            if pymorphy_item:
                # Находим лучший вариант разбора pymorphy2
                best_variant = self._select_best_variant(slovnet_item, pymorphy_item['variants'])
                
                if best_variant:
                    integrated_item = {
                        'token': token,
                        'pos': slovnet_item['pos'],  # Используем контекстную часть речи от slovnet
                        'lemma': best_variant['lemma'],  # Используем лемму от pymorphy2
                        'slovnet_features': slovnet_item['features'],
                        'pymorphy_features': best_variant['features'],
                        'start': slovnet_item['start'],
                        'stop': slovnet_item['stop'],
                        'sentence_id': slovnet_item['sentence_id']
                    }
                    
                    integrated_results.append(integrated_item)
                    
                    # Собираем глаголы и местоимения
                    if slovnet_item['pos'] == 'VERB':
                        self.verbs_list.add(best_variant['lemma'])
                    
                    if slovnet_item['pos'] == 'PRON':
                        self.pronouns.append({
                            'token': token,
                            'lemma': best_variant['lemma'],
                            'pos': slovnet_item['pos'],
                            'features': slovnet_item['features'],
                            'start': slovnet_item['start'],
                            'stop': slovnet_item['stop']
                        })
                else:
                    # Если не удалось найти подходящий вариант, используем первый
                    self.logger.warning(f"Не удалось найти подходящий вариант разбора для токена '{token}'")
                    integrated_item = {
                        'token': token,
                        'pos': slovnet_item['pos'],
                        'lemma': token.lower(),  # Используем токен как лемму
                        'slovnet_features': slovnet_item['features'],
                        'pymorphy_features': {},
                        'start': slovnet_item['start'],
                        'stop': slovnet_item['stop'],
                        'sentence_id': slovnet_item['sentence_id']
                    }
                    integrated_results.append(integrated_item)
            else:
                # Токен не найден в pymorphy2 (возможно, пунктуация или неизвестное слово)
                integrated_item = {
                    'token': token,
                    'pos': slovnet_item['pos'],
                    'lemma': token.lower(),
                    'slovnet_features': slovnet_item['features'],
                    'pymorphy_features': {},
                    'start': slovnet_item['start'],
                    'stop': slovnet_item['stop'],
                    'sentence_id': slovnet_item['sentence_id']
                }
                integrated_results.append(integrated_item)
        
        self.integrated_morph_data = integrated_results
        return integrated_results
    
    def _select_best_variant(self, slovnet_item: Dict, pymorphy_variants: List[Dict]) -> Optional[Dict]:
        """
        Выбор лучшего варианта разбора pymorphy2 на основе контекстной информации slovnet
        
        Args:
            slovnet_item: Результат анализа slovnet
            pymorphy_variants: Варианты разбора pymorphy2
            
        Returns:
            Лучший вариант разбора или None
        """
        slovnet_pos = slovnet_item['pos']
        slovnet_features = slovnet_item['features']
        token = slovnet_item['token']
        

        
        # Сначала ищем варианты с совпадающей частью речи
        expected_pymorphy_pos = self.pos_mapping.get(slovnet_pos)
        matching_pos_variants = []
        
        for variant in pymorphy_variants:
            if expected_pymorphy_pos == variant['pos']:
                matching_pos_variants.append(variant)
        
        if not matching_pos_variants:
            # Для некоторых случаев делаем дополнительные проверки
            if slovnet_pos == 'PRON' and 'NPRO' not in available_pos:
                # Ищем другие варианты местоимений
                for variant in pymorphy_variants:
                    if 'PRO' in variant['pos']:
                        matching_pos_variants.append(variant)
            
            if not matching_pos_variants:
                # Возвращаем первый вариант с наивысшим score
                return max(pymorphy_variants, key=lambda x: x['score']) if pymorphy_variants else None
        
        # Если есть только один вариант с совпадающей частью речи
        if len(matching_pos_variants) == 1:
            return matching_pos_variants[0]
        
        # Если несколько вариантов, выбираем по грамматическим признакам
        best_variant = self._select_by_features(slovnet_features, matching_pos_variants)
        
        if best_variant:
            return best_variant
        
        # Если не удалось выбрать по признакам, возвращаем первый с наивысшим score
        best_by_score = max(matching_pos_variants, key=lambda x: x['score'])
        return best_by_score
    
    def _select_by_features(self, slovnet_features: Dict, pymorphy_variants: List[Dict]) -> Optional[Dict]:
        """
        Выбор варианта по грамматическим признакам
        
        Args:
            slovnet_features: Признаки slovnet
            pymorphy_variants: Варианты pymorphy2
            
        Returns:
            Лучший вариант или None
        """
        best_variant = None
        best_score = 0
        
        # Маппинг признаков между slovnet и pymorphy2
        feature_mapping = {
            'Case': 'case',
            'Number': 'number', 
            'Gender': 'gender',
            'Tense': 'tense',
            'Person': 'person',
            'Mood': 'mood',
            'Voice': 'voice',
            'Aspect': 'aspect',
            'Animacy': 'animacy',
            'Degree': 'degree'
        }
        
        for variant in pymorphy_variants:
            score = 0
            pymorphy_features = variant['features']
            
            # Сравниваем грамматические признаки
            for slovnet_feature, slovnet_value in slovnet_features.items():
                # Ищем соответствующий признак в pymorphy2
                pymorphy_feature = feature_mapping.get(slovnet_feature)
                if pymorphy_feature and pymorphy_feature in pymorphy_features:
                    pymorphy_value = pymorphy_features[pymorphy_feature]
                    if self._normalize_feature_value(slovnet_value) == self._normalize_feature_value(pymorphy_value):
                        score += 1
            
            if score > best_score:
                best_score = score
                best_variant = variant
        
        return best_variant if best_score > 0 else None
    
    def _normalize_feature_value(self, value: str) -> str:
        """
        Нормализация значения грамматического признака для сравнения
        
        Args:
            value: Значение признака
            
        Returns:
            Нормализованное значение
        """
        # Приводим к нижнему регистру и убираем лишние символы
        return value.lower().strip()
    
    def get_verbs_list(self) -> Set[str]:
        """Получить список глаголов"""
        return self.verbs_list
    
    def get_pronouns(self) -> List[Dict]:
        """Получить список местоимений"""
        return self.pronouns
    
    def get_integrated_morph_data(self) -> List[Dict]:
        """Получить интегрированные морфологические данные"""
        return self.integrated_morph_data 
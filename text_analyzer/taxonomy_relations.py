from typing import List, Dict
from .relations_base import BaseRelationsAnalyzer

class TaxonomyRelationsAnalyzer(BaseRelationsAnalyzer):
    """Анализатор таксономических отношений"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация анализатора таксономических отношений"""
        super().__init__(data_path)
    
    def analyze_taxonomy(self, text: str, entities: List[Dict], actions: List[Dict]) -> List[Dict]:
        """
        Анализ таксономических отношений (class/subclasses, class/instances)
        
        Args:
            text: Обработанный текст
            entities: Список сущностей
            actions: Список действий
            
        Returns:
            Список таксономических отношений
        """
        self.logger.info("Анализируем таксономические отношения...")
        
        relations = []
        
        # Проверяем, что текст не пустой
        if not text or not text.strip():
            return relations
        
        sents, sent_texts = self._prepare_text_for_analysis(text)
        
        if not sent_texts:
            return relations
        
        syntax_markup_iter = self.syntax.map(sent_texts)
        morph_markup_iter = self.morph.map(sent_texts)
        
        for syntax_markup, morph_markup in zip(syntax_markup_iter, morph_markup_iter):
            combined_tokens = self._get_combined_tokens(syntax_markup, morph_markup)
            dependents = self._build_dependents_dict(combined_tokens)
            
            # Ищем таксономические отношения
            for token in combined_tokens:
                if token.pos in ['NOUN', 'PROPN']:
                    # Ищем отношения "является" через связочные конструкции
                    children = dependents.get(int(token.id), [])
                    for child in children:
                        if child.rel == 'cop' and child.pos == 'AUX':
                            # Ищем подлежащее для связки
                            for other_token in combined_tokens:
                                if (other_token.head_id == child.id and 
                                    other_token.rel == 'nsubj' and 
                                    other_token.pos in ['NOUN', 'PROPN']):
                                    
                                    class_entity_id = self._find_entity_by_token(token, entities)
                                    instance_entity_id = self._find_entity_by_token(other_token, entities)
                                    
                                    if class_entity_id and instance_entity_id and class_entity_id != instance_entity_id:
                                        relations.append({
                                            'class_entity_id': class_entity_id,
                                            'class_text': token.text,
                                            'instance_entity_id': instance_entity_id,
                                            'instance_text': other_token.text,
                                            'relation_type': 'taxonomy',
                                            'taxonomy_type': 'instance_of',
                                            'syntactic_relation': 'cop',
                                            'analysis_method': 'algorithmic'
                                        })
                    
                    # Ищем отношения "включает" через конструкции с "такие как", "например"
                    for i, other_token in enumerate(combined_tokens):
                        if (other_token.text.lower() in ['такие', 'например', 'включая'] and 
                            i + 1 < len(combined_tokens) and 
                            combined_tokens[i + 1].text.lower() in ['как', 'как', 'включая']):
                            
                            # Ищем существительное перед "такие как"
                            if i > 0:
                                class_token = combined_tokens[i - 1]
                                if class_token.pos in ['NOUN', 'PROPN']:
                                    class_entity_id = self._find_entity_by_token(class_token, entities)
                                    
                                    # Ищем существительные после "такие как"
                                    for j in range(i + 2, len(combined_tokens)):
                                        instance_token = combined_tokens[j]
                                        if instance_token.pos in ['NOUN', 'PROPN']:
                                            instance_entity_id = self._find_entity_by_token(instance_token, entities)
                                            
                                            if class_entity_id and instance_entity_id and class_entity_id != instance_entity_id:
                                                relations.append({
                                                    'class_entity_id': class_entity_id,
                                                    'class_text': class_token.text,
                                                    'instance_entity_id': instance_entity_id,
                                                    'instance_text': instance_token.text,
                                                    'relation_type': 'taxonomy',
                                                    'taxonomy_type': 'includes',
                                                    'syntactic_relation': 'enumeration',
                                                    'analysis_method': 'algorithmic'
                                                })
        
        self.logger.info(f"Анализ таксономических отношений завершен. Найдено {len(relations)} отношений.")
        return relations 
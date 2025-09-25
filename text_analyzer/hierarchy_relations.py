from typing import List, Dict
from .relations_base import BaseRelationsAnalyzer

class HierarchyRelationsAnalyzer(BaseRelationsAnalyzer):
    """Анализатор иерархических отношений"""
    
    def __init__(self, data_path: str = 'data/'):
        """Инициализация анализатора иерархических отношений"""
        super().__init__(data_path)
    
    def analyze_hierarchy(self, text: str, entities: List[Dict], actions: List[Dict]) -> List[Dict]:
        """
        Анализ иерархических отношений (parent/children)
        
        Args:
            text: Обработанный текст
            entities: Список сущностей
            actions: Список действий
            
        Returns:
            Список иерархических отношений
        """
        self.logger.info("Анализируем иерархические отношения...")
        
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
            
            # Ищем иерархические отношения через синтаксические связи
            for token in combined_tokens:
                if token.pos in ['NOUN', 'PROPN']:
                    # Ищем дочерние элементы через nmod (именные модификаторы)
                    children = dependents.get(int(token.id), [])
                    for child in children:
                        if child.rel == 'nmod' and child.pos in ['NOUN', 'PROPN']:
                            parent_entity_id = self._find_entity_by_token(token, entities)
                            child_entity_id = self._find_entity_by_token(child, entities)
                            
                            if parent_entity_id and child_entity_id and parent_entity_id != child_entity_id:
                                relations.append({
                                    'parent_entity_id': parent_entity_id,
                                    'parent_text': token.text,
                                    'child_entity_id': child_entity_id,
                                    'child_text': child.text,
                                    'relation_type': 'hierarchy',
                                    'syntactic_relation': 'nmod',
                                    'analysis_method': 'algorithmic'
                                })
                    
                    # Ищем дочерние элементы через appos (приложения)
                    for child in children:
                        if child.rel == 'appos' and child.pos in ['NOUN', 'PROPN']:
                            parent_entity_id = self._find_entity_by_token(token, entities)
                            child_entity_id = self._find_entity_by_token(child, entities)
                            
                            if parent_entity_id and child_entity_id and parent_entity_id != child_entity_id:
                                relations.append({
                                    'parent_entity_id': parent_entity_id,
                                    'parent_text': token.text,
                                    'child_entity_id': child_entity_id,
                                    'child_text': child.text,
                                    'relation_type': 'hierarchy',
                                    'syntactic_relation': 'appos',
                                    'analysis_method': 'algorithmic'
                                })
        
        self.logger.info(f"Анализ иерархических отношений завершен. Найдено {len(relations)} отношений.")
        return relations 
from typing import List, Dict, Optional
from .action_participants import ActionParticipantsAnalyzer
from .parameter_values import ParameterValuesAnalyzer
from .hierarchy_relations import HierarchyRelationsAnalyzer
from .taxonomy_relations import TaxonomyRelationsAnalyzer

class RelationsAnalyzer:
    """Основной класс для анализа отношений между действиями и сущностями с комбинированным подходом"""
    
    def __init__(self, data_path: str = 'data/', llama_server_url: Optional[str] = None):
        """Инициализация анализатора отношений"""
        self.data_path = data_path
        
        # Инициализация специализированных анализаторов
        self.action_participants_analyzer = ActionParticipantsAnalyzer(data_path, llama_server_url)
        self.parameter_values_analyzer = ParameterValuesAnalyzer(data_path, llama_server_url)
        self.hierarchy_relations_analyzer = HierarchyRelationsAnalyzer(data_path)
        self.taxonomy_relations_analyzer = TaxonomyRelationsAnalyzer(data_path)
    
    def analyze_relations(self, text: str, entities: List[Dict], actions: List[Dict], syntax_data: Dict = None) -> Dict:
        """
        Основной метод анализа отношений между действиями и сущностями
        
        Args:
            text: Обработанный текст
            entities: Список сущностей
            actions: Список действий
            syntax_data: Синтаксические данные (опционально)
            
        Returns:
            Словарь с различными типами отношений
        """
        # Анализируем различные типы отношений
        action_participants = self.action_participants_analyzer.analyze_participants(text, entities, actions, syntax_data)
        # parameter_values = self.parameter_values_analyzer.analyze_parameters(text, entities, actions)
        # hierarchy_relations = self.hierarchy_relations_analyzer.analyze_hierarchy(text, entities, actions)
        # taxonomy_relations = self.taxonomy_relations_analyzer.analyze_taxonomy(text, entities, actions)
        
        result = {
            'action_participants': action_participants,
            'parameter_values': [],
            'hierarchy_relations': [],
            'taxonomy_relations': [],
            'summary': {
                'total_action_participants': len(action_participants),
                'total_parameter_values': 0,
                'total_hierarchy_relations': 0,
                'total_taxonomy_relations': 0
            }
        }
        
        return result 
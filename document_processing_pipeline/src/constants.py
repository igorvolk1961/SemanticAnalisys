"""
Константы для названий этапов пайплайна
"""

# Основные этапы пайплайна
CACHE_CHECK = "cache_check"
STRUCTURE_EXTRACTION = "structure_extraction"
TOPIC_FRAGMENTATION = "topic_fragmentation"
STRUCTURE_ENRICHMENT = "structure_enrichment"

# Этапы обработки фрагментов (подэтапы structure_enrichment)
LINGUISTIC_ANALYSIS = "linguistic_analysis"
SIMPLE_COREFERENCE = "simple_coreference"
LLM_COREFERENCE = "llm_coreference"
SIMPLE_ELLIPSIS = "simple_ellipsis"
LLM_ELLIPSIS = "llm_ellipsis"
NER_SPACY = "ner_spacy"
ZEROSHOT_CLASSIFICATION = "zeroshot_classification"
RULE_BASED_ACTIONS = "rule_based_actions"
ENTITY_BUILDER = "entity_builder"
LLM_ACTIONS = "llm_actions"
SYNTACTIC_PARSING = "syntactic_parsing"
RULE_BASED_ROLES = "rule_based_roles"
LLM_ROLES = "llm_roles"

# Полный порядок всех этапов (основных и подэтапов) в порядке выполнения
ALL_STAGES_ORDER = [
    # Основные этапы пайплайна
    CACHE_CHECK,
    STRUCTURE_EXTRACTION, 
    TOPIC_FRAGMENTATION,
    # STRUCTURE_ENRICHMENT,  # Закомментировано: это контейнер для подэтапов, не предшествует им
    
    # Подэтапы structure_enrichment (этапы обработки фрагментов)
    LINGUISTIC_ANALYSIS,
    RULE_BASED_ACTIONS,
    ENTITY_BUILDER,
    SIMPLE_COREFERENCE,
    LLM_COREFERENCE,
    SIMPLE_ELLIPSIS,
    LLM_ELLIPSIS,
    NER_SPACY,
    ZEROSHOT_CLASSIFICATION,
    LLM_ACTIONS,
    SYNTACTIC_PARSING,
    RULE_BASED_ROLES,
    LLM_ROLES
]

# Дополнительные этапы (убрано - кэширование происходит на уровне отдельных этапов)

# Список этапов обработки фрагментов для фильтрации
FRAGMENT_STAGES = [
    LINGUISTIC_ANALYSIS,
    SIMPLE_COREFERENCE,
    LLM_COREFERENCE,
    SIMPLE_ELLIPSIS,
    LLM_ELLIPSIS,
    NER_SPACY,
    ZEROSHOT_CLASSIFICATION,
    RULE_BASED_ACTIONS,
    ENTITY_BUILDER,
    LLM_ACTIONS,
    SYNTACTIC_PARSING,
    RULE_BASED_ROLES,
    LLM_ROLES
]

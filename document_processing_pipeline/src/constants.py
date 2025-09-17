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
TEXT_UPDATE = "text_update"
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
    
    # Подэтапы structure_enrichment (этапы обработки фрагментов) в порядке выполнения
    LINGUISTIC_ANALYSIS,      # 1. Лингвистический анализ
    RULE_BASED_ACTIONS,       # 2. Правила действий
    ENTITY_BUILDER,           # 3. Построение сущностей
    SIMPLE_COREFERENCE,       # 4. Простая кореференция
    LLM_COREFERENCE,          # 5. LLM кореференция
    SIMPLE_ELLIPSIS,          # 6. Простая эллипсис
    LLM_ELLIPSIS,             # 7. LLM эллипсис
    TEXT_UPDATE,              # 8. Обновление текста на основе замен
    NER_SPACY,                # 9. NER SpaCy
    ZEROSHOT_CLASSIFICATION,  # 9. Классификация
    LLM_ACTIONS,              # 10. LLM действия
    SYNTACTIC_PARSING,        # 11. Синтаксический парсинг
    RULE_BASED_ROLES,         # 12. Правила ролей
    LLM_ROLES                 # 13. LLM роли
]

# Дополнительные этапы (убрано - кэширование происходит на уровне отдельных этапов)

# Список этапов обработки фрагментов для фильтрации (в порядке выполнения)
FRAGMENT_STAGES = [
    LINGUISTIC_ANALYSIS,      # 1. Лингвистический анализ
    RULE_BASED_ACTIONS,       # 2. Правила действий
    ENTITY_BUILDER,           # 3. Построение сущностей
    SIMPLE_COREFERENCE,       # 4. Простая кореференция
    LLM_COREFERENCE,          # 5. LLM кореференция
    SIMPLE_ELLIPSIS,          # 6. Простая эллипсис
    LLM_ELLIPSIS,             # 7. LLM эллипсис
    TEXT_UPDATE,              # 8. Обновление текста на основе замен
    NER_SPACY,                # 9. NER SpaCy
    ZEROSHOT_CLASSIFICATION,  # 9. Классификация
    LLM_ACTIONS,              # 10. LLM действия
    SYNTACTIC_PARSING,        # 11. Синтаксический парсинг
    RULE_BASED_ROLES,         # 12. Правила ролей
    LLM_ROLES                 # 13. LLM роли
]

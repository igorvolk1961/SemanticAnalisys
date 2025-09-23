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
SPECIAL_PROCESSING = "special_processing"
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
    SIMPLE_COREFERENCE,       # 2. Простая кореференция
    LLM_COREFERENCE,          # 3. LLM кореференция
    SIMPLE_ELLIPSIS,          # 4. Простая эллипсис
    LLM_ELLIPSIS,             # 5. LLM эллипсис
    TEXT_UPDATE,              # 6. Обновление текста на основе замен
    SPECIAL_PROCESSING,       # 7. Специальная обработка
    RULE_BASED_ACTIONS,       # 8. Правила действий
    ENTITY_BUILDER,           # 9. Построение сущностей
    RULE_BASED_ROLES,         # 10. Правила ролей
    LLM_ROLES,                # 11. LLM роли
    NER_SPACY,                # 12. NER SpaCy
    ZEROSHOT_CLASSIFICATION,  # 13. Классификация
    LLM_ACTIONS,              # 14. LLM действия
    SYNTACTIC_PARSING         # 15. Синтаксический парсинг
]

# Дополнительные этапы (убрано - кэширование происходит на уровне отдельных этапов)

# Список этапов обработки фрагментов для фильтрации (в порядке выполнения)
FRAGMENT_STAGES = [
    LINGUISTIC_ANALYSIS,      # 1. Лингвистический анализ
    SIMPLE_COREFERENCE,       # 2. Простая кореференция
    LLM_COREFERENCE,          # 3. LLM кореференция
    SIMPLE_ELLIPSIS,          # 4. Простая эллипсис
    LLM_ELLIPSIS,             # 5. LLM эллипсис
    TEXT_UPDATE,              # 6. Обновление текста на основе замен
    SPECIAL_PROCESSING,       # 7. Специальная обработка
    RULE_BASED_ACTIONS,       # 8. Правила действий
    ENTITY_BUILDER,           # 9. Построение сущностей
    NER_SPACY,                # 10. NER SpaCy
    ZEROSHOT_CLASSIFICATION,  # 11. Классификация
    LLM_ACTIONS,              # 12. LLM действия
    SYNTACTIC_PARSING,        # 13. Синтаксический парсинг
    RULE_BASED_ROLES,         # 14. Правила ролей
    LLM_ROLES                 # 15. LLM роли
]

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
RULE_BASED_ACTIONS = "rule_based_actions"
ENTITY_BUILDER = "entity_builder"
LLM_NER_EXTENSION = "llm_ner_extension"
LLM_RELATIONS = "llm_relations"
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
    LLM_NER_EXTENSION,        # 10. LLM расширение NER категорий
    LLM_RELATIONS,            # 11. LLM определение отношений между сущностями
    RULE_BASED_ROLES,         # 12. Правила ролей
    LLM_ROLES                 # 13. LLM роли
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
    LLM_NER_EXTENSION,        # 10. LLM расширение NER категорий
    LLM_RELATIONS,            # 11. LLM определение отношений между сущностями
    RULE_BASED_ROLES,         # 12. Правила ролей
    LLM_ROLES                 # 13. LLM роли
]

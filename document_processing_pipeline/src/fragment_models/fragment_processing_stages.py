"""
Модели для этапов обработки фрагмента
"""

from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field
from enum import Enum


class FragmentProcessingStage(str, Enum):
    """Этапы обработки фрагмента"""
    LINGUISTIC_ANALYSIS = "linguistic_analysis"   # 1. SpaCy лингвистический анализ
    SIMPLE_COREFERENCE = "simple_coreference"     # 2. Простое разрешение кореференций
    LLM_COREFERENCE = "llm_coreference"           # 3. LLM разрешение кореференций
    SIMPLE_ELLIPSIS = "simple_ellipsis"           # 4. Простое разрешение эллипсисов
    LLM_ELLIPSIS = "llm_ellipsis"                 # 5. LLM разрешение эллипсисов
    TEXT_UPDATE = "text_update"                   # 6. Обновление текста на основе замен
    SPECIAL_PROCESSING = "special_processing"     # 7. Специальная обработка
    RULE_BASED_ACTIONS = "rule_based_actions"     # 8. Правила для действий-существительных
    ENTITY_BUILDER = "entity_builder"             # 9. Сборка сущностей из токенов
    LLM_NER_EXTENSION = "llm_ner_extension"       # 10. LLM расширение NER категорий
    LLM_RELATIONS = "llm_relations"               # 11. LLM определение отношений между сущностями
    RULE_BASED_ROLES = "rule_based_roles"         # 12. Правила для ролей участников
    LLM_ROLES = "llm_roles"                       # 13. LLM для ролей участников


class LinguisticAnalysisResult(BaseModel):
    """Результат лингвистического анализа с использованием SpaCy и Slovnet"""
    tokens: List[Dict[str, Any]] = Field(default_factory=list, description="Токены с полной морфологической и синтаксической информацией")
    sentences: List[Dict[str, Any]] = Field(default_factory=list, description="Предложения с границами")
    ner_entities: List[Dict[str, Any]] = Field(default_factory=list, description="NER-сущности с позициями в тексте")
    
    # Агрегированная статистика
    token_count: int = Field(0, description="Общее количество токенов")
    sentence_count: int = Field(0, description="Общее количество предложений")
    pos_distribution: Dict[str, int] = Field(default_factory=dict, description="Распределение частей речи")
    lemma_count: int = Field(0, description="Количество уникальных лемм")
    
    # Результаты отдельных анализаторов (только для отладки, не сохраняются в кэш)
    spacy_analysis: Optional[Dict[str, Any]] = Field(None, description="Результаты анализа SpaCy", exclude=True)
    slovnet_analysis: Optional[Dict[str, Any]] = Field(None, description="Результаты анализа Slovnet", exclude=True)
    
    # Информация о совместимости и объединении токенов
    compatibility_issues: List[str] = Field(default_factory=list, description="Проблемы совместимости между SpaCy и Slovnet")
    merge_operations: List[Dict[str, Any]] = Field(default_factory=list, description="Операции объединения токенов")
    
    def __init__(self, **data):
        super().__init__(**data)
        # Кэш для индексов (не сохраняется в кэш, создается динамически)
        self._tokens_by_global_id: Optional[Dict[int, Dict[str, Any]]] = None
        self._tokens_by_spacy_index: Optional[Dict[str, Dict[str, Any]]] = None
    
    @property
    def tokens_by_global_id(self) -> Dict[int, Dict[str, Any]]:
        """Получает индекс токенов по global_id, создавая его при необходимости"""
        if self._tokens_by_global_id is None:
            from utils.token_indexing_utils import create_token_indexes
            self._tokens_by_global_id, self._tokens_by_spacy_index = create_token_indexes(self.tokens)
        return self._tokens_by_global_id
    
    @property
    def tokens_by_spacy_index(self) -> Dict[str, Dict[str, Any]]:
        """Получает индекс токенов по spacy_index, создавая его при необходимости"""
        if self._tokens_by_spacy_index is None:
            from utils.token_indexing_utils import create_token_indexes
            self._tokens_by_global_id, self._tokens_by_spacy_index = create_token_indexes(self.tokens)
        return self._tokens_by_spacy_index


class CoreferenceResult(BaseModel):
    """Результат разрешения кореференций"""
    resolved_text: str = Field(..., description="Текст с разрешенными кореференциями")
    coreference_chains: List[Dict[str, Any]] = Field(default_factory=list, description="Цепочки кореференций")
    method: str = Field(..., description="Метод разрешения (simple/llm)")
    needs_llm_resolution: bool = Field(False, description="Нужна ли обработка LLM")
    unresolved_pronouns: List[Dict[str, Any]] = Field(default_factory=list, description="Неразрешенные местоимения")


class EllipsisResult(BaseModel):
    """Результат разрешения эллипсисов"""
    resolved_text: str = Field(..., description="Текст с разрешенными эллипсисами")
    ellipsis_markers: List[Dict[str, Any]] = Field(default_factory=list, description="Маркеры эллипсисов")
    method: str = Field(..., description="Метод разрешения (simple/llm)")
    needs_llm_resolution: bool = Field(False, description="Нужна ли обработка LLM")


class RoleExtractionResult(BaseModel):
    """Результат извлечения ролей участников действий"""
    entities: List[Dict[str, Any]] = Field(default_factory=list, description="Обогащенные сущности с ролями")
    needs_llm_resolution: bool = Field(False, description="Требуется ли LLM разрешение для неопределенных ролей")


class EntityRecognitionResult(BaseModel):
    """Результат распознавания именованных сущностей"""
    entities: List[Dict[str, Any]] = Field(default_factory=list, description="Найденные сущности")
    entity_categories: Dict[str, List[str]] = Field(default_factory=dict, description="Категории сущностей")
    confidence: float = Field(0.0, description="Общая уверенность")
    method: str = Field(..., description="Метод распознавания (spacy/zeroshot)")


class ActionExtractionResult(BaseModel):
    """Результат извлечения действий по правилам"""
    actions: List[Dict[str, Any]] = Field(default_factory=list, description="Найденные действия")
    action_count: int = Field(0, description="Количество найденных действий")
    confidence: float = Field(0.8, description="Уверенность в извлечении")
    method: str = Field("rules", description="Метод извлечения")


class EntityBuilderResult(BaseModel):
    """Результат сборки сущностей из токенов"""
    entities: List[Dict[str, Any]] = Field(default_factory=list, description="Созданные сущности")
    entity_count: int = Field(0, description="Количество созданных сущностей")
    processed_tokens: List[str] = Field(default_factory=list, description="Обработанные токены")
    unprocessed_tokens: List[str] = Field(default_factory=list, description="Необработанные токены (не пунктуация)")
    entity_types: Dict[str, int] = Field(default_factory=dict, description="Распределение типов сущностей")
    actions: List[Dict[str, Any]] = Field(default_factory=list, description="Созданные действия")
    action_count: int = Field(0, description="Количество созданных действий")
    token_entity_mapping: Dict[str, str] = Field(default_factory=dict, description="Соответствие токенов сущностям (global_id -> entity_id)")
    token_action_mapping: Dict[str, str] = Field(default_factory=dict, description="Соответствие токенов действиям (global_id -> action_id)")


class RoleAssignmentResult(BaseModel):
    """Результат назначения ролей участников"""
    roles: List[Dict[str, Any]] = Field(default_factory=list, description="Назначенные роли")
    role_mappings: Dict[str, str] = Field(default_factory=dict, description="Соответствие ролей")
    confidence: float = Field(0.0, description="Общая уверенность")
    method: str = Field(..., description="Метод назначения (rules/llm)")


class NERExtensionResult(BaseModel):
    """Результат расширения NER категорий с помощью LLM"""
    entities: List[Dict[str, Any]] = Field(default_factory=list, description="Обновленные сущности с расширенными NER категориями")
    categories_applied: int = Field(0, description="Количество сущностей, к которым применены новые категории")
    errors: List[str] = Field(default_factory=list, description="Ошибки обработки")


class RelationsResult(BaseModel):
    """Результат определения отношений между сущностями с помощью LLM"""
    parents: Dict[str, List[str]] = Field(default_factory=dict, description="Родительские отношения: parent_id -> [child_ids]")
    classes: Dict[str, List[str]] = Field(default_factory=dict, description="Классовые отношения: class_id -> [instance_ids]")
    parameters: Dict[str, List[str]] = Field(default_factory=dict, description="Параметрические отношения: parameter_id -> [value_ids]")
    relations_found: int = Field(0, description="Общее количество найденных отношений")
    errors: List[str] = Field(default_factory=list, description="Ошибки обработки")


class FragmentProcessingState(BaseModel):
    """Расширенное состояние фрагмента с результатами всех этапов"""
    
    # Идентификаторы
    fragment_id: str = Field(..., description="Уникальный идентификатор фрагмента")
    document_id: str = Field(..., description="Идентификатор документа")
    fragment_number: int = Field(..., description="Номер фрагмента")
    global_fragment_number: int = Field(..., description="Глобальный номер фрагмента в документе")
    
    # Содержимое фрагмента
    topic: str = Field(..., description="Тема фрагмента")
    content: str = Field(..., description="Содержимое фрагмента")
    
    # Результаты этапов обработки
    linguistic_analysis: Optional[LinguisticAnalysisResult] = Field(None, description="Лингвистический анализ")
    simple_coreference: Optional[CoreferenceResult] = Field(None, description="Простое разрешение кореференций")
    llm_coreference: Optional[CoreferenceResult] = Field(None, description="LLM разрешение кореференций")
    simple_ellipsis: Optional[EllipsisResult] = Field(None, description="Простое разрешение эллипсисов")
    llm_ellipsis: Optional[EllipsisResult] = Field(None, description="LLM разрешение эллипсисов")
    text_update: Optional[LinguisticAnalysisResult] = Field(None, description="Обновление текста на основе замен")
    special_processing: Optional[LinguisticAnalysisResult] = Field(None, description="Специальная обработка")
    updated_text: Optional[str] = Field(None, description="Обновленный текст фрагмента после применения замен")
    updated_linguistic_analysis: Optional[LinguisticAnalysisResult] = Field(None, description="Обновленный лингвистический анализ")
    rule_based_actions: Optional[ActionExtractionResult] = Field(None, description="Правила для действий")
    entity_builder: Optional[EntityBuilderResult] = Field(None, description="Сборка сущностей из токенов")
    llm_ner_extension: Optional[NERExtensionResult] = Field(None, description="LLM расширение NER категорий")
    llm_relations: Optional[RelationsResult] = Field(None, description="LLM определение отношений между сущностями")
    rule_based_roles: Optional[RoleExtractionResult] = Field(None, description="Правила для ролей")
    llm_roles: Optional[RoleExtractionResult] = Field(None, description="LLM для ролей")
    
    # Метаданные
    current_stage: Optional[FragmentProcessingStage] = Field(None, description="Текущий этап")
    errors: List[str] = Field(default_factory=list, description="Ошибки обработки")
    is_completed: bool = Field(default=False, description="Завершен ли фрагмент")
    
    # Управление пропуском этапов
    stages_to_skip: List[str] = Field(default_factory=list, description="Этапы, которые нужно пропустить")
    
    # Принудительный перезапуск
    force_restart: bool = Field(default=False, description="Принудительный перезапуск всех последующих этапов")
    
    # Кэш
    cache_key: Optional[str] = Field(None, description="Ключ кэша для фрагмента")
    
    # Временные поля (не сохраняются в кэше и результате)
    processing_flags: Dict[str, Any] = Field(default_factory=dict, description="Флаги обработки", exclude=True)
    debug_info: Dict[str, Any] = Field(default_factory=dict, description="Отладочная информация", exclude=True)
    temporary_data: Dict[str, Any] = Field(default_factory=dict, description="Временные данные", exclude=True)
    
    # Обратная совместимость (deprecated)
    linguistic_analysis_old: Optional[Dict[str, Any]] = Field(None, description="Старый формат (deprecated)")


class FragmentProcessingConfig(BaseModel):
    """Конфигурация обработки фрагментов"""
    
    # Включение/отключение этапов
    enable_linguistic_analysis: bool = Field(True, description="Включить лингвистический анализ")
    enable_simple_coreference: bool = Field(True, description="Включить простое разрешение кореференций")
    enable_llm_coreference: bool = Field(True, description="Включить LLM разрешение кореференций")
    enable_simple_ellipsis: bool = Field(True, description="Включить простое разрешение эллипсисов")
    enable_llm_ellipsis: bool = Field(True, description="Включить LLM разрешение эллипсисов")
    enable_rule_based_actions: bool = Field(True, description="Включить правила для действий")
    enable_rule_based_roles: bool = Field(True, description="Включить правила для ролей")
    enable_llm_roles: bool = Field(True, description="Включить LLM для ролей")
    
    # Пороги уверенности
    coreference_confidence_threshold: float = Field(0.7, description="Порог уверенности для кореференций")
    ellipsis_confidence_threshold: float = Field(0.7, description="Порог уверенности для эллипсисов")
    entity_confidence_threshold: float = Field(0.6, description="Порог уверенности для сущностей")
    action_confidence_threshold: float = Field(0.6, description="Порог уверенности для действий")
    role_confidence_threshold: float = Field(0.6, description="Порог уверенности для ролей")
    
    # Настройки LLM
    llm_model: str = Field("gpt-4", description="Модель LLM для обработки")
    llm_temperature: float = Field(0.1, description="Температура LLM")
    llm_max_tokens: int = Field(1000, description="Максимальное количество токенов")
    
    # Настройки SpaCy
    spacy_model: str = Field("ru_core_news_sm", description="Модель SpaCy")
    
    # Настройки кэширования
    enable_caching: bool = Field(True, description="Включить кэширование")
    cache_ttl: int = Field(3600, description="Время жизни кэша в секундах")

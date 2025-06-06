from pydantic import BaseModel, ValidationError
from typing import List, Optional

class ActionLink(BaseModel):
    action_id: str
    role: str

class EntityLink(BaseModel):
    entity_id: str
    role: str

class DataItem(BaseModel):
    parameter: str
    value: str
    action_links: List[ActionLink] = []
    entity_links: List[EntityLink] = []

class Action(BaseModel):
    id: str
    text: str
    tense: str
    voice: str
    modality: str
    negation_scope: str
    aspect: str
    links: List[ActionLink] = []
    items: List[str] = []
    role_in_item_list: str = "none"

class Entity(BaseModel):
    id: str
    text: str
    category: str
    links: List[ActionLink] = []
    items: List[str] = []
    role_in_item_list: str = "none"

class LLMOutput(BaseModel):
    reasoning: dict
    actions: List[Action] = []
    entities: List[Entity] = []
    data: List[DataItem] = []

def validate_output_schema(data: dict):
    try:
        LLMOutput(**data)
    except ValidationError as e:
        raise ValueError(f"Schema validation failed: {e.errors()}")
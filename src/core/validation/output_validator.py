from pydantic import BaseModel, ValidationError
from typing import List, Optional

class ActionLink(BaseModel):
    action_id: str
    role: str

class DataItem(BaseModel):
    parameter: str
    value: str
    action_links: List[ActionLink] = []

class OutputSchema(BaseModel):
    actions: List[dict] = []
    entities: List[dict] = []
    data: List[DataItem] = []

def validate_output(data: dict) -> bool:
    try:
        OutputSchema(**data)
        return True
    except ValidationError as e:
        raise ValueError(f"Output validation failed: {e}")
from abc import ABC, abstractmethod
from typing import List, Dict, Any

class BaseBackend(ABC):
    @abstractmethod
    async def generate(self, prompts: List[str]) -> List[Dict[str, Any]]:
        pass

    @classmethod
    @abstractmethod
    def from_config(cls, config: Dict) -> 'BaseBackend':
        pass
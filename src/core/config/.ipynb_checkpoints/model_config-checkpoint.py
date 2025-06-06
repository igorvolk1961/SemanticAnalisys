from pydantic import BaseModel, Field, field_validator
from typing import Literal, Dict, Any, Optional
from enum import Enum
from pathlib import Path
import yaml


class BackendType(str, Enum):
    OLLAMA = "ollama"
    VLLM = "vllm"
    OPENAI = "openai"
    LLAMACPP = "llamacpp"


class OllamaConfig(BaseModel):
    base_url: str = Field("http://localhost:11434")
    model_name: str = Field("mistral")
    temperature: float = Field(0.7, ge=0, le=1)
    num_ctx: int = Field(2048, ge=512)


class VLLMConfig(BaseModel):
    model_name: str
    dtype: str = Field("bfloat16")
    tensor_parallel_size: int = Field(1, ge=1)
    max_model_len: int = Field(4096, ge=512)
    max_num_seqs: int = Field(4, ge=1)
    temperature: float = Field(0.1, ge=0, le=1)
    top_p: float = Field(0.9, ge=0.8, le=1)
    max_tokens: int = Field(2000, ge=256)


class OpenAIConfig(BaseModel):
    api_key: str
    model_name: str = Field("gpt-3.5-turbo")
    max_tokens: int = Field(2000)


class LlamaCppConfig(BaseModel):
    base_url: str = Field("http://localhost:8080")
    model_name: str
    temperature: float = Field(0.7, ge=0, le=1)
    top_p: float = Field(0.9, ge=0.8, le=1)
    max_tokens: int = Field(2000, ge=256)
    n_ctx: int = Field(2048, ge=512)
    timeout: int = Field(300, ge=60)

class ModelBackendConfig(BaseModel):
    type: BackendType
    ollama: Optional[OllamaConfig] = None
    vllm: Optional[VLLMConfig] = None
    openai: Optional[OpenAIConfig] = None
    llamacpp: Optional[LlamaCppConfig] = None

    @classmethod
    def create(cls, backend_type: str, params: Dict[str, Any]):
        """Фабричный метод для создания конфига"""
        config = {
            "type": BackendType(backend_type.lower())
        }
        backend_type = config["type"]

        if backend_type == BackendType.OLLAMA:
            config["ollama"] = OllamaConfig(**params)
        elif backend_type == BackendType.VLLM:
            config["vllm"] = VLLMConfig(**params)
        elif backend_type == BackendType.OPENAI:
            config["openai"] = OpenAIConfig(**params)
        elif backend_type == BackendType.LLAMACPP:
            config["llamacpp"] = LlamaCppConfig(**params)

        return cls(**config)


class ModelConfig(BaseModel):
    name: str
    backend: ModelBackendConfig
    prompt_template: str
    validation_strict: bool = False

    @classmethod
    def from_yaml(cls, config_path: str) -> 'ModelConfig':
        """Load model config from YAML file"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)

        # Создаем конфиг бэкенда
        backend_data = config_data['backend']
        backend_config = ModelBackendConfig.create(
            backend_type=backend_data['type'],
            params=backend_data.get('params', {})
        )

        return cls(
            name=config_data['name'],
            backend=backend_config,
            prompt_template=config_data['prompt_template'],
            validation_strict=config_data.get('validation', {}).get('strict', False)
        )
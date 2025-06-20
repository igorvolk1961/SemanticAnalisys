from pydantic import BaseModel, Field, field_validator
from typing import Literal, Dict, Any, Optional
from enum import Enum
from pathlib import Path
import yaml


class BackendType(str, Enum):
    VLLM = "vllm"
    LLAMACPP = "llamacpp"
    OPENAI_VLLM = "openai_vllm"
    DEEPSEEK = "deepseek"
    SLOVNET = "slovnet"


class VLLMConfig(BaseModel):
    model_name: str
    dtype: str = Field("bfloat16")
    tensor_parallel_size: int = Field(1, ge=1)
    max_model_len: int = Field(4096, ge=512)
    max_num_seqs: int = Field(4, ge=1)
    temperature: float = Field(0.1, ge=0, le=1)
    top_p: float = Field(0.9, ge=0.8, le=1)
    max_tokens: int = Field(2000, ge=256)

class LlamaCppConfig(BaseModel):
    model_name: str
    base_url: str = Field("http://localhost:8080")
    temperature: float = Field(0.7, ge=0, le=1)
    top_p: float = Field(0.9, ge=0.8, le=1)
    max_tokens: int = Field(2000, ge=256)
    n_ctx: int = Field(2048, ge=512)
    timeout: int = Field(300, ge=60)

class OpenAIvLLMConfig(BaseModel):
    model_name: str
    base_url: str = Field("http://localhost:8000/v1")
    api_key: str = Field("EMPTY")
    timeout: int = Field(300, ge=60)
    # Generation parameters
    temperature: float = Field(1.0, ge=0, le=1)
    top_p: float = Field(0.9, ge=0.8, le=1)
    top_k: int = Field(50, ge=1, description="Top K tokens to consider for sampling")
    max_tokens: int = Field(2000, ge=256)
    frequency_penalty: float = Field(0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(0, ge=-2.0, le=2.0)
    n: int = Field(1, ge=1)
    max_num_seqs: int = Field(10, ge=1, description="Maximum number of sequences to process in one batch")
    # Chat template parameters
    chat_template_kwargs: Dict[str, Any] = Field(default_factory=lambda: {
        "enable_thinking": False,
        "system_template": "You are a helpful assistant."
    })
    # SSH tunnel configuration
    remote_host: Optional[str] = None
    remote_port: Optional[int] = Field(None, ge=1, le=65535)
    ssh_user: Optional[str] = None
    ssh_password: Optional[str] = None
    vllm_port: Optional[int] = Field(None, ge=1, le=65535)
    # Tunnel timeouts
    pre_password_delay: int = Field(4, ge=1)
    post_password_delay: int = Field(10, ge=1)
    connection_timeout: int = Field(5, ge=1)
    retry_delay: int = Field(3, ge=1)
    max_attempts: int = Field(5, ge=1)

class SlovnetConfig(BaseModel):
    model_name: Optional[str] = Field("slovnet", description="Model name for slovnet")
    base_url: str = Field("http://localhost:8001")
    api_key: str = Field("EMPTY")
    timeout: int = Field(300, ge=60)
    # Model paths for local slovnet
    slovnet_path: Optional[str] = None
    navec_path: Optional[str] = None
    # SSH tunnel configuration
    remote_host: Optional[str] = None
    remote_port: Optional[int] = Field(None, ge=1, le=65535)
    ssh_user: Optional[str] = None
    ssh_password: Optional[str] = None
    slovnet_port: Optional[int] = Field(None, ge=1, le=65535)
    # Tunnel timeouts
    pre_password_delay: int = Field(4, ge=1)
    post_password_delay: int = Field(10, ge=1)
    connection_timeout: int = Field(5, ge=1)
    retry_delay: int = Field(3, ge=1)
    max_attempts: int = Field(5, ge=1)

class DeepSeekConfig(BaseModel):
    model_name: str
    base_url: str = Field("https://api.deepseek.com/v1")
    api_key: str = Field("")
    temperature: float = Field(1.0, ge=0, le=1)
    top_p: float = Field(0.9, ge=0.8, le=1)
    max_tokens: int = Field(2000, ge=256)
    frequency_penalty: float = Field(0, ge=-2.0, le=2.0)
    presence_penalty: float = Field(0, ge=-2.0, le=2.0)
    n: int = Field(1, ge=1)
    timeout: int = Field(300, ge=60)

class ModelBackendConfig(BaseModel):
    type: BackendType
    vllm: Optional[VLLMConfig] = None
    llamacpp: Optional[LlamaCppConfig] = None
    openai_vllm: Optional[OpenAIvLLMConfig] = None
    deepseek: Optional[DeepSeekConfig] = None
    slovnet: Optional[SlovnetConfig] = None

    @classmethod
    def create(cls, backend_type: str, params: Dict[str, Any]):
        """Фабричный метод для создания конфига"""
        config = {
            "type": BackendType(backend_type.lower())
        }
        backend_type = config["type"]

        if backend_type == BackendType.VLLM:
            config["vllm"] = VLLMConfig(**params)
        elif backend_type == BackendType.LLAMACPP:
            config["llamacpp"] = LlamaCppConfig(**params)
        elif backend_type == BackendType.OPENAI_VLLM:
            config["openai_vllm"] = OpenAIvLLMConfig(**params)
        elif backend_type == BackendType.DEEPSEEK:
            config["deepseek"] = DeepSeekConfig(**params)
        elif backend_type == BackendType.SLOVNET:
            config["slovnet"] = SlovnetConfig(**params)

        return cls(**config)


class ModelConfig(BaseModel):
    name: str
    backend: ModelBackendConfig
    prompt_template: Optional[str] = None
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
            prompt_template=config_data.get('prompt_template'),
            validation_strict=config_data.get('validation', {}).get('strict', False)
        )
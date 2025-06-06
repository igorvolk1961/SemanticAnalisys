from .vllm_backend import VLLMBackend
from .llamacpp_backend import LlamaCppBackend
from core.config.model_config import BackendType

def create_backend(backend_config, app_config):
    pass
    if backend_config.type == BackendType.VLLM:
        return VLLMBackend(
            logging_config=app_config.logging.dict(),
            **backend_config.vllm.dict())
    elif config.type == BackendType.LLAMACPP:
        return LlamaCppBackend(
            logging_config=app_config.logging.dict(),
            **backend_config.llamacpp.dict())
raise ValueError(f"Unsupported backend type: {backend_config.type}")

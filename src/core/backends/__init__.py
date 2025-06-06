from core.config.model_config import BackendType

def create_backend(backend_config, app_config):
    if backend_config.type == BackendType.VLLM:
        from .vllm_backend import VLLMBackend
        return VLLMBackend(
            logging_config=app_config.logging.dict(),
            **backend_config.vllm.dict())
    elif backend_config.type == BackendType.LLAMACPP:
        from .llamacpp_backend import LlamaCppBackend
        return LlamaCppBackend(
            logging_config=app_config.logging.dict(),
            **backend_config.llamacpp.dict())
    elif backend_config.type == BackendType.OPENAI_VLLM:
        from .openai_vllm_sync_backend import OpenAIvLLMSyncBackend
        return OpenAIvLLMSyncBackend(
            logging_config=app_config.logging.dict(),
            **backend_config.openai_vllm.dict())
    raise ValueError(f"Unsupported backend type: {backend_config.type}")

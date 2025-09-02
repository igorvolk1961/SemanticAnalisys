"""
Backend implementations for different LLM services.
"""

from core.config.model_config import BackendType

def create_backend(backend_config, app_config):
    if backend_config.type == BackendType.VLLM:
        from core.backends.vllm_backend import VLLMBackend
        return VLLMBackend(
            logging_config=app_config.logging.dict(),
            **backend_config.vllm.dict())
    elif backend_config.type == BackendType.LLAMACPP:
        from core.backends.llamacpp_backend import LlamaCppBackend
        return LlamaCppBackend(
            logging_config=app_config.logging.dict(),
            **backend_config.llamacpp.dict())
    elif backend_config.type == BackendType.OPENAI_VLLM:
        from core.backends.openai_vllm_backend import OpenAIvLLMBackend
        return OpenAIvLLMBackend(
            logging_config=app_config.logging.dict(),
            model_config=backend_config.openai_vllm.dict())
    elif backend_config.type == BackendType.DEEPSEEK:
        from core.backends.deepseek_backend import DeepSeekBackend
        return DeepSeekBackend(
            logging_config=app_config.logging.dict(),
            model_config=backend_config.deepseek.dict())
    elif backend_config.type == BackendType.SLOVNET:
        from document_processing_pipeline.src.backends.slovnet_backend import SlovnetBackend
        return SlovnetBackend(
            logging_config=app_config.logging.dict(),
            model_config=backend_config.slovnet.dict())
    raise ValueError(f"Unsupported backend type: {backend_config.type}")

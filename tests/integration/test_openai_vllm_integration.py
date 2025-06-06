import pytest
import json
import os
from datetime import datetime
from src.core.backends.openai_vllm_backend import OpenAIvLLMBackend
from src.core.config.model_config import ModelConfig, BackendType

@pytest.fixture
def mock_logging_config():
    return {
        "level": "INFO",
        "file": None
    }

@pytest.fixture
def test_config():
    return {
        "name": "test-model",
        "backend": {
            "type": "openai_vllm",
            "params": {
                "model_name": "test-model",
                "base_url": "http://localhost:8000/v1",
                "api_key": "test-key",
                "temperature": 0.7,
                "top_p": 0.9,
                "max_tokens": 1024,
                "timeout": 300
            }
        },
        "prompt_template": "Test template: {text}",
        "validation": {
            "strict": False
        }
    }

@pytest.fixture
def model_config(test_config, tmp_path):
    # Save config to temporary file
    config_file = tmp_path / "test_config.yaml"
    with open(config_file, 'w') as f:
        json.dump(test_config, f)
    
    return ModelConfig.from_yaml(str(config_file))

@pytest.mark.integration
@pytest.mark.asyncio
async def test_backend_with_model_config(model_config, mock_logging_config):
    """Test backend integration with model configuration"""
    backend = OpenAIvLLMBackend(
        logging_config=mock_logging_config,
        **model_config.backend.openai_vllm.dict()
    )
    
    try:
        # Test simple prompt
        test_prompt = "Test prompt"
        results = await backend.generate([test_prompt])
        
        assert len(results) == 1
        assert isinstance(results[0], dict)
        
        # Test batch processing
        test_prompts = ["Test prompt 1", "Test prompt 2"]
        results = await backend.generate(test_prompts)
        
        assert len(results) == 2
        assert all(isinstance(r, dict) for r in results)
        
    finally:
        await backend.close()

@pytest.mark.integration
@pytest.mark.asyncio
async def test_metrics_collection(model_config, mock_logging_config, tmp_path):
    """Test metrics collection in integration environment"""
    backend = OpenAIvLLMBackend(
        logging_config=mock_logging_config,
        **model_config.backend.openai_vllm.dict()
    )
    
    try:
        # Generate some test data
        test_prompts = ["Test prompt 1", "Test prompt 2"]
        await backend.generate(test_prompts)
        
        # Save metrics
        metrics_file = backend.save_metrics(str(tmp_path))
        
        # Verify metrics file
        assert os.path.exists(metrics_file)
        with open(metrics_file, 'r') as f:
            metrics_data = json.load(f)
            
            # Check structure
            assert "requests" in metrics_data
            assert "system_metrics" in metrics_data
            
            # Check request metrics
            requests = metrics_data["requests"]
            assert len(requests) == 2
            
            # Verify metrics content
            for request_id, metrics in requests.items():
                assert "success" in metrics
                assert "latency" in metrics
                assert "system_metrics" in metrics
                assert "prompt" in metrics
                
                if metrics["success"]:
                    assert "output_tokens" in metrics
                
    finally:
        await backend.close()

@pytest.mark.integration
@pytest.mark.asyncio
async def test_error_handling(model_config, mock_logging_config):
    """Test error handling in integration environment"""
    backend = OpenAIvLLMBackend(
        logging_config=mock_logging_config,
        **model_config.backend.openai_vllm.dict()
    )
    
    try:
        # Test with invalid prompt
        test_prompt = ""  # Empty prompt
        results = await backend.generate([test_prompt])
        
        assert len(results) == 1
        assert "error" in results[0]
        
        # Test with very long prompt
        long_prompt = "x" * 10000  # Very long prompt
        results = await backend.generate([long_prompt])
        
        assert len(results) == 1
        assert isinstance(results[0], dict)
        
    finally:
        await backend.close()

@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_requests(model_config, mock_logging_config):
    """Test handling of concurrent requests"""
    backend = OpenAIvLLMBackend(
        logging_config=mock_logging_config,
        **model_config.backend.openai_vllm.dict()
    )
    
    try:
        # Generate multiple batches of requests
        test_prompts = [
            [f"Test prompt {i}_{j}" for j in range(3)]
            for i in range(3)
        ]
        
        # Process all batches concurrently
        results = await asyncio.gather(*[
            backend.generate(prompts)
            for prompts in test_prompts
        ])
        
        # Verify results
        assert len(results) == 3  # Number of batches
        assert all(len(batch) == 3 for batch in results)  # Each batch has 3 prompts
        assert all(all(isinstance(r, dict) for r in batch) for batch in results)
        
    finally:
        await backend.close() 
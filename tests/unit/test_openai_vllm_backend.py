import pytest
import json
from unittest.mock import Mock, patch, AsyncMock
from datetime import datetime
from src.core.backends.openai_vllm_backend import OpenAIvLLMBackend, SystemMetrics

@pytest.fixture
def mock_logging_config():
    return {
        "level": "INFO",
        "file": None
    }

@pytest.fixture
def backend_config():
    return {
        "base_url": "http://localhost:8000/v1",
        "api_key": "test-key",
        "model_name": "test-model",
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 1024,
        "timeout": 300
    }

@pytest.fixture
async def backend(mock_logging_config, backend_config):
    backend = OpenAIvLLMBackend(logging_config=mock_logging_config, **backend_config)
    yield backend
    await backend.close()

@pytest.mark.asyncio
async def test_backend_initialization(backend, mock_logging_config, backend_config):
    """Test backend initialization with config"""
    assert backend.base_url == backend_config["base_url"]
    assert backend.model_name == backend_config["model_name"]
    assert backend.api_key == backend_config["api_key"]
    assert backend.timeout == backend_config["timeout"]
    assert backend.generation_params["temperature"] == backend_config["temperature"]
    assert backend.generation_params["top_p"] == backend_config["top_p"]
    assert backend.generation_params["max_tokens"] == backend_config["max_tokens"]

@pytest.mark.asyncio
async def test_system_metrics(backend):
    """Test system metrics collection"""
    metrics = await backend._get_system_metrics()
    assert isinstance(metrics, SystemMetrics)
    assert 0 <= metrics.cpu_usage <= 100
    assert 0 <= metrics.ram_usage <= 100

@pytest.mark.asyncio
async def test_successful_request(backend):
    """Test successful request processing"""
    test_prompt = "Test prompt"
    test_response = {
        "choices": [{
            "message": {
                "content": '{"result": "test result"}'
            }
        }],
        "usage": {
            "completion_tokens": 10
        }
    }
    
    mock_response = AsyncMock()
    mock_response.status = 200
    mock_response.json = AsyncMock(return_value=test_response)
    
    mock_session = AsyncMock()
    mock_session.post = AsyncMock(return_value=mock_response)
    
    with patch('aiohttp.ClientSession', return_value=mock_session):
        result, metrics = await backend._send_request(mock_session, test_prompt, "test_id")
        
        assert result == {"result": "test result"}
        assert metrics["success"] is True
        assert metrics["output_tokens"] == 10
        assert "latency" in metrics
        assert "system_metrics" in metrics

@pytest.mark.asyncio
async def test_failed_request(backend):
    """Test failed request handling"""
    test_prompt = "Test prompt"
    
    mock_response = AsyncMock()
    mock_response.status = 500
    
    mock_session = AsyncMock()
    mock_session.post = AsyncMock(return_value=mock_response)
    
    with patch('aiohttp.ClientSession', return_value=mock_session):
        result, metrics = await backend._send_request(mock_session, test_prompt, "test_id")
        
        assert "error" in result
        assert metrics["success"] is False
        assert "latency" in metrics
        assert "system_metrics" in metrics

@pytest.mark.asyncio
async def test_invalid_json_response(backend):
    """Test handling of invalid JSON response"""
    test_prompt = "Test prompt"
    test_response = {
        "choices": [{
            "message": {
                "content": "Invalid JSON content"
            }
        }]
    }
    
    mock_response = AsyncMock()
    mock_response.status = 200
    mock_response.json = AsyncMock(return_value=test_response)
    
    mock_session = AsyncMock()
    mock_session.post = AsyncMock(return_value=mock_response)
    
    with patch('aiohttp.ClientSession', return_value=mock_session):
        result, metrics = await backend._send_request(mock_session, test_prompt, "test_id")
        
        assert "error" in result
        assert "raw" in result
        assert metrics["success"] is False

@pytest.mark.asyncio
async def test_batch_processing(backend):
    """Test batch processing of multiple prompts"""
    test_prompts = ["Test prompt 1", "Test prompt 2"]
    test_responses = [
        {
            "choices": [{
                "message": {
                    "content": '{"result": "test result 1"}'
                }
            }],
            "usage": {"completion_tokens": 10}
        },
        {
            "choices": [{
                "message": {
                    "content": '{"result": "test result 2"}'
                }
            }],
            "usage": {"completion_tokens": 10}
        }
    ]
    
    mock_responses = []
    for resp in test_responses:
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value=resp)
        mock_responses.append(mock_resp)
    
    mock_session = AsyncMock()
    mock_session.post = AsyncMock(side_effect=mock_responses)
    
    with patch('aiohttp.ClientSession', return_value=mock_session):
        results = await backend.generate(test_prompts)
        
        assert len(results) == 2
        assert results[0] == {"result": "test result 1"}
        assert results[1] == {"result": "test result 2"}

@pytest.mark.asyncio
async def test_metrics_saving(backend, tmp_path):
    """Test metrics saving functionality"""
    # Simulate some requests
    test_prompts = ["Test prompt 1", "Test prompt 2"]
    test_responses = [
        {
            "choices": [{
                "message": {
                    "content": '{"result": "test result 1"}'
                }
            }],
            "usage": {"completion_tokens": 10}
        },
        {
            "choices": [{
                "message": {
                    "content": '{"result": "test result 2"}'
                }
            }],
            "usage": {"completion_tokens": 10}
        }
    ]
    
    mock_responses = []
    for resp in test_responses:
        mock_resp = AsyncMock()
        mock_resp.status = 200
        mock_resp.json = AsyncMock(return_value=resp)
        mock_responses.append(mock_resp)
    
    mock_session = AsyncMock()
    mock_session.post = AsyncMock(side_effect=mock_responses)
    
    with patch('aiohttp.ClientSession', return_value=mock_session):
        await backend.generate(test_prompts)
        
        # Save metrics
        metrics_file = backend.save_metrics(str(tmp_path))
        
        # Verify metrics file
        assert metrics_file.exists()
        with open(metrics_file, 'r') as f:
            metrics_data = json.load(f)
            assert "requests" in metrics_data
            assert "system_metrics" in metrics_data
            assert len(metrics_data["requests"]) == 2 
import pytest
from src.core.processing.batch_processor import BatchProcessor
from src.core.validation.output_validator import validate_output


@pytest.mark.asyncio
async def test_processing():
    mock_config = {
        "name": "mock-model",
        "dtype": "float16",
        "max_seq_len": 1024,
        "temperature": 0.1,
        "top_p": 0.9
    }

    processor = BatchProcessor(mock_config)
    test_text = "Температура воды 25°C"

    # Здесь должен быть mock для LLM
    result = await processor.process_batch([test_text], "{text}")

    assert validate_output(result[0])
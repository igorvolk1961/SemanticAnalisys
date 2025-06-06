# main.py
import asyncio
from core.config.app_config import AppConfig
from core.config.model_config import ModelConfig
from core.processing.batch_processor import BatchProcessor
from core.processing.preprocessing import load_and_preprocess_document
from core.processing.postprocessing import save_processed_document
from core.processing.fragment_extractor import extract_fragments


async def process_document():
    # Загрузка конфигурации
    model_config = ModelConfig.from_yaml("config/model/vllm.yaml")
    app_config = AppConfig.from_yaml("config/app/default.yaml")

    # Настройка логирования
    from utils.logger import setup_logging
    setup_logging(app_config.logging)
    
    processor = BatchProcessor(model_config, app_config)

    # Предобработка документа
    document = load_and_preprocess_document(app_config)

    # Извлечение фрагментов
    fragments = extract_fragments(document, app_config)
    texts = [frag["content"] if frag["content"] else frag["text"]
             for frag in fragments]

    # Обработка фрагментов
    results = await processor.process_batch(texts)

    # Постобработка и сохранение
    await save_processed_document(document, fragments, results, app_config)


def main():
    asyncio.run(process_document())


if __name__ == "__main__":
    main()
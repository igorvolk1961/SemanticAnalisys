# main.py
import asyncio
import os
from loguru import logger
from core.config.app_config import AppConfig
from core.config.model_config import ModelConfig
from core.processing.batch_processor import BatchProcessor
from core.processing.preprocessing import load_and_preprocess_document
from core.processing.postprocessing import save_processed_document
from core.processing.fragment_extractor import extract_fragments
from utils.logger import setup_logging

async def process_document():
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    # Загрузка конфигурации
#    app_config = AppConfig.from_yaml("config/app/get_topics.yaml")
#    app_config = AppConfig.from_yaml("config/app/get_analogs.yaml")
#    app_config = AppConfig.from_yaml("config/app/get_entities.yaml")
    app_config = AppConfig.from_yaml("config/app/get_conllu_working.yaml")
    backend_config_path = app_config.processing.backend_config
    model_config = ModelConfig.from_yaml(backend_config_path)

    # Настройка логирования
    setup_logging(app_config.logging)
    logger.info("Starting document processing")
    
    processor = BatchProcessor(model_config, app_config)

    try:
        # Предобработка документа
        document = load_and_preprocess_document(app_config)

        # Извлечение фрагментов
        fragments = extract_fragments(document, app_config)
        texts = [frag.get("content", frag.get("text", ""))
                for frag in fragments]

        # Обработка фрагментов
        results = await processor.process_batch(texts)

        # Постобработка и сохранение
        await save_processed_document(document, fragments, results, app_config, processor.stats)
    finally:
        # Закрываем ресурсы
        if processor.backend:
            if hasattr(processor.backend, 'close'):
                if asyncio.iscoroutinefunction(processor.backend.close):
                    await processor.backend.close()
                else:
                    processor.backend.close()

def main():
    asyncio.run(process_document())

if __name__ == "__main__":
    main()
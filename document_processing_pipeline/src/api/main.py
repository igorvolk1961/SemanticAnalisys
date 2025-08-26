"""
FastAPI приложение для обработки документов
"""

import time
from typing import List
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
import sys
from pathlib import Path
from contextlib import asynccontextmanager

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from models import ProcessingRequest, ProcessingResponse, DocumentState
from pipeline.graph import pipeline
from cache.manager import cache_manager
from config import config


# Создание FastAPI приложения
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan events для FastAPI"""
    # Startup
    logger.info("Запуск Document Processing Pipeline API")
    api_config = config.get_api_config()
    logger.info(f"API конфигурация: {api_config}")
    
    yield
    
    # Shutdown
    logger.info("Остановка Document Processing Pipeline API")

app = FastAPI(
    title="Document Processing Pipeline",
    description="Промышленная система обработки документов с гибридным подходом",
    version="1.0.0",
    lifespan=lifespan
)

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)





@app.get("/")
async def root():
    """Корневой endpoint"""
    return {
        "message": "Document Processing Pipeline API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Проверка здоровья системы"""
    return {
        "status": "healthy",
        "pipeline": pipeline.get_stats(),
        "cache": cache_manager.get_stats()
    }


@app.post("/process", response_model=ProcessingResponse)
async def process_document(request: ProcessingRequest):
    """Обработка документа"""
    start_time = time.time()
    
    try:
        # Обработка документа через пайплайн
        result_state = await pipeline.process_document(
            text=request.text,
            document_id=request.document_id
        )
        
        # Формирование ответа
        processing_time = time.time() - start_time
        
        response = ProcessingResponse(
            document_id=result_state.document_id,
            status=result_state.processing_stage.value,
            processing_time=processing_time,
            cache_hit=bool(result_state.cached_result),
            errors=result_state.errors
        )
        
        # Добавление результатов в ответ
        if result_state.is_completed:
            response.result = {
                "structure": result_state.structure,
                "linguistic_analysis": result_state.linguistic_analysis,
                "semantic_roles": result_state.semantic_roles,
                "llm_results": result_state.llm_results
            }
        
        logger.info(f"Документ {result_state.document_id} обработан за {processing_time:.2f}с")
        return response
        
    except Exception as e:
        logger.error(f"Ошибка обработки документа: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/process/batch")
async def process_documents_batch(requests: List[ProcessingRequest]):
    """Пакетная обработка документов"""
    start_time = time.time()
    
    try:
        results = []
        
        for request in requests:
            result_state = await pipeline.process_document(
                text=request.text,
                document_id=request.document_id
            )
            
            results.append({
                "document_id": result_state.document_id,
                "status": result_state.processing_stage.value,
                "errors": result_state.errors,
                "completed": result_state.is_completed
            })
        
        processing_time = time.time() - start_time
        
        return {
            "results": results,
            "total_documents": len(requests),
            "processing_time": processing_time
        }
        
    except Exception as e:
        logger.error(f"Ошибка пакетной обработки: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Получение статистики системы"""
    return {
        "pipeline": pipeline.get_stats(),
        "cache": cache_manager.get_stats(),
        "config": {
            "backend": config.get_backend_config().dict(),
            "cache": config.get_cache_config().dict(),
            "pipeline": config.get_pipeline_config().dict()
        }
    }


@app.post("/cache/clear")
async def clear_cache():
    """Очистка кэша"""
    try:
        success = cache_manager.clear()
        return {"success": success, "message": "Кэш очищен" if success else "Ошибка очистки кэша"}
    except Exception as e:
        logger.error(f"Ошибка очистки кэша: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/pipeline/stage/{stage_name}")
async def update_stage_config(stage_name: str, enabled: bool):
    """Обновление конфигурации этапа"""
    try:
        pipeline.update_stage_config(stage_name, enabled)
        return {"success": True, "message": f"Этап {stage_name} {'включен' if enabled else 'отключен'}"}
    except Exception as e:
        logger.error(f"Ошибка обновления конфигурации этапа: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pipeline/stages")
async def get_stages():
    """Получение информации об этапах"""
    return pipeline.get_stats()


if __name__ == "__main__":
    import uvicorn
    import asyncio
    
    api_config = config.get_api_config()
    
    # Проверяем аргументы командной строки
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--direct":
        # Прямой запуск пайплайна для отладки
        print("🚀 Прямой запуск пайплайна (без API сервера)")
        print("=" * 50)
        
        # Парсим аргументы командной строки
        input_file = None
        output_file = None
        output_format = "json"
        
        i = 2
        while i < len(sys.argv):
            if sys.argv[i] == "--input" and i + 1 < len(sys.argv):
                input_file = sys.argv[i + 1]
                i += 2
            elif sys.argv[i] == "--output" and i + 1 < len(sys.argv):
                output_file = sys.argv[i + 1]
                i += 2
            elif sys.argv[i] == "--format" and i + 1 < len(sys.argv):
                output_format = sys.argv[i + 1]
                i += 2
            else:
                i += 1
        
        # Если не указаны файлы, используем настройки из конфига
        if not input_file or not output_file:
            manual_config = config.get_manual_mode_config()
            input_file = input_file or manual_config.get("input_file", "data/input/example.txt")
            output_file = output_file or manual_config.get("output_file", "data/output/result.json")
            output_format = output_format or manual_config.get("output_format", "json")
        
        print(f"📁 Входной файл: {input_file}")
        print(f"📄 Выходной файл: {output_file}")
        print(f"🔧 Формат вывода: {output_format}")
        
        async def test_pipeline():
            # Читаем входной файл
            try:
                input_path = Path(input_file)
                if not input_path.exists():
                    print(f"❌ Входной файл не найден: {input_file}")
                    return
                
                with open(input_path, 'r', encoding='utf-8') as f:
                    test_text = f.read()
                
                print(f"📄 Прочитан файл: {len(test_text)} символов")
                
            except Exception as e:
                print(f"❌ Ошибка чтения файла: {e}")
                return
            
            try:
                # Запуск пайплайна
                result = await pipeline.process_document(
                    text=test_text,
                    document_id=f"doc_{input_path.stem}"
                )
                
                print(f"\n✅ Обработка завершена!")
                print(f"🆔 ID документа: {result.document_id}")
                print(f"📊 Этап: {result.processing_stage.value}")
                print(f"⏱️  Время обработки: {getattr(result, 'processing_time', 'N/A')}")
                print(f"💾 Кэш использован: {bool(result.cached_result)}")
                
                if result.errors:
                    print(f"⚠️  Ошибки: {result.errors}")
                
                # Сохраняем результат
                try:
                    output_path = Path(output_file)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    if output_format.lower() == "json":
                        import json
                        with open(output_path, 'w', encoding='utf-8') as f:
                            json.dump({
                                "document_id": result.document_id,
                                "processing_stage": result.processing_stage.value,
                                "is_completed": result.is_completed,
                                "errors": result.errors,
                                "structure": result.structure,
                                "linguistic_analysis": result.linguistic_analysis,
                                "semantic_roles": result.semantic_roles,
                                "llm_results": result.llm_results,
                                "cached_result": result.cached_result
                            }, f, ensure_ascii=False, indent=2)
                    
                    elif output_format.lower() == "yaml":
                        import yaml
                        with open(output_path, 'w', encoding='utf-8') as f:
                            yaml.dump({
                                "document_id": result.document_id,
                                "processing_stage": result.processing_stage.value,
                                "is_completed": result.is_completed,
                                "errors": result.errors,
                                "structure": result.structure,
                                "linguistic_analysis": result.linguistic_analysis,
                                "semantic_roles": result.semantic_roles,
                                "llm_results": result.llm_results,
                                "cached_result": result.cached_result
                            }, f, default_flow_style=False, allow_unicode=True)
                    
                    elif output_format.lower() == "txt":
                        with open(output_path, 'w', encoding='utf-8') as f:
                            f.write(f"Document ID: {result.document_id}\n")
                            f.write(f"Processing Stage: {result.processing_stage.value}\n")
                            f.write(f"Completed: {result.is_completed}\n")
                            f.write(f"Errors: {result.errors}\n\n")
                            f.write(f"Structure: {result.structure}\n\n")
                            f.write(f"Linguistic Analysis: {result.linguistic_analysis}\n\n")
                            f.write(f"Semantic Roles: {result.semantic_roles}\n\n")
                            f.write(f"LLM Results: {result.llm_results}\n")
                    
                    print(f"💾 Результат сохранен в: {output_file}")
                    
                except Exception as e:
                    print(f"❌ Ошибка сохранения результата: {e}")
                
                # Статистика кэша
                cache_stats = cache_manager.get_cache_info()
                print(f"\n📈 Статистика кэша:")
                print(f"   Размер: {cache_stats.get('memory_cache_size', 0)} записей")
                print(f"   Redis: {'✅' if cache_stats.get('redis_connected') else '❌'}")
                print(f"   Файл: {cache_stats.get('cache_file_path', 'N/A')}")
                
            except Exception as e:
                print(f"❌ Ошибка обработки: {e}")
                import traceback
                traceback.print_exc()
        
        # Запуск теста
        asyncio.run(test_pipeline())
        
    else:
        # Запуск API сервера
        print("🌐 Запуск Document Processing Pipeline API сервера")
        print(f"📍 Адрес: http://{api_config.get('host', '0.0.0.0')}:{api_config.get('port', 8000)}")
        print("📖 Документация: http://localhost:8000/docs")
        print("=" * 50)
        
        uvicorn.run(
            app,  # Используем объект app напрямую
            host=api_config.get("host", "0.0.0.0"),
            port=api_config.get("port", 8000),
            reload=api_config.get("debug", True)
        ) 
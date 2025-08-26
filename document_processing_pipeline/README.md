# Document Processing Pipeline

Промышленная система обработки документов с гибридным подходом, использующая LangGraph для построения пайплайна обработки.

## 🚀 Быстрый старт

### Запуск API сервера (рекомендуется)
```bash
cd document_processing_pipeline
python src/api/main.py
```

API будет доступен по адресу: http://localhost:8000
Документация: http://localhost:8000/docs

### Прямой запуск пайплайна (для отладки)
```bash
cd document_processing_pipeline
python src/api/main.py --direct
```

Этот режим запускает пайплайн напрямую без веб-сервера, что удобно для отладки и тестирования.

## 🏗️ Архитектура

### Этапы обработки
1. **cache_check** - проверка кэша
2. **structure_extraction** - извлечение структуры документа
3. **linguistic_analysis** - лингвистический анализ
4. **semantic_roles** - анализ семантических ролей
5. **llm_processing** - LLM обработка

### Кэширование
- **Redis** (основной) - для продакшена
- **Persistent in-memory** (fallback) - автоматически при недоступности Redis
- **Автоматическое сохранение** между запусками программы

## 📁 Структура проекта

```
document_processing_pipeline/
├── src/
│   ├── api/           # FastAPI приложение
│   ├── cache/         # Менеджер кэширования
│   ├── config/        # Конфигурация
│   ├── models/        # Pydantic модели
│   ├── pipeline/      # LangGraph пайплайн
│   └── stages/        # Этапы обработки
├── config/            # Конфигурационные файлы
├── data/              # Данные для тестирования
└── tests/             # Тесты
```

## ⚙️ Конфигурация

Основные настройки в `config/config.yaml`:
- API настройки (хост, порт)
- Кэширование (Redis, TTL)
- Бэкенды (VLLM, Ollama, LlamaCPP)
- Этапы пайплайна
- Логирование

## 🔧 Разработка

### Добавление нового этапа
1. Создать класс в `src/stages/`
2. Унаследовать от `BaseStage`
3. Реализовать метод `process()`
4. Добавить в `pipeline/graph.py`

### Тестирование
```bash
# Запуск тестов
pytest tests/

# Тестирование кэша
python test_persistent_cache.py
```

## 📊 API Endpoints

- `GET /` - информация о системе
- `GET /health` - проверка здоровья
- `POST /process` - обработка одного документа
- `POST /process/batch` - пакетная обработка
- `GET /stats` - статистика системы
- `POST /cache/clear` - очистка кэша
- `PUT /pipeline/stage/{stage}` - управление этапами

## 🚨 Устранение неполадок

### Redis недоступен
Система автоматически переключается на persistent in-memory кэш. Проверьте:
- Запущен ли Redis сервер
- Правильность настроек в config.yaml

### Ошибки импорта
Убедитесь, что запускаете из правильной директории:
```bash
cd document_processing_pipeline
python src/api/main.py
```

## 📈 Мониторинг

- Логи в реальном времени
- Статистика кэша
- Метрики производительности
- Состояние этапов пайплайна 
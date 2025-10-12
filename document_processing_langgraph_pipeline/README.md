# Document Processing Pipeline

Промышленная система обработки документов с гибридным подходом, использующая LangGraph для построения пайплайна обработки и комбинирующая rule-based и LLM методы для семантического анализа текста.

## 🚀 Основные возможности

- **Многоэтапная обработка документов** с использованием LangGraph
- **Гибридный подход**: комбинация rule-based и LLM методов
- **Лингвистический анализ** с поддержкой SpaCy и Slovnet
- **Кэширование результатов** с Redis и fallback на persistent in-memory кэш
- **REST API** для интеграции с внешними системами
- **Конфигурируемые этапы обработки** через YAML
- **Поддержка SSH-туннелей** для удаленных LLM серверов

## 📋 Архитектура

### Основные этапы пайплайна

1. **Cache Check** - проверка кэша на наличие готовых результатов
2. **Structure Extraction** - извлечение структуры документа
3. **Topic Fragmentation** - разбиение на тематические фрагменты
4. **Structure Enrichment** - обогащение структуры с помощью LLM

### Этапы обработки фрагментов

1. **Linguistic Analysis** - лингвистический анализ (SpaCy + Slovnet)
2. **Simple Coreference** - простая кореференция
3. **Simple Ellipsis** - обработка эллипсиса
4. **Text Update** - обновление текста на основе замен
5. **Special Processing** - специальная обработка
6. **Rule-based Actions** - правила действий
7. **Entity Builder** - построение сущностей
8. **Rule-based Roles** - правила ролей

## 🛠 Установка и настройка

### Требования

- Python 3.8+
- Redis (опционально, есть fallback на persistent кэш)

### Установка зависимостей

```bash
pip install -r requirements.txt
```

### Основные зависимости

- **FastAPI** - веб-фреймворк для API
- **LangGraph** - построение графов обработки
- **SpaCy** - лингвистический анализ
- **PyMorphy2** - морфологический анализ
- **Redis** - кэширование
- **Loguru** - логирование

### Конфигурация

Основные настройки находятся в `config/config.yaml`:

```yaml
# API настройки
api:
  host: "0.0.0.0"
  port: 8000

# Кэширование
cache:
  enabled: true
  redis_host: "localhost"
  redis_port: 6379

# Бэкенды LLM
backends:
  type: "vllm"  # vllm, ollama, llamacpp
  vllm:
    base_url: "http://localhost:8000/v1"
    model: "yandex/YandexGPT-5-Lite-8B-instruct"

# Этапы пайплайна
pipeline:
  stages:
    cache_check: true
    structure_extraction: true
    topic_fragmentation: true
    structure_enrichment: true
```

## 🚀 Запуск

### Интерактивный режим

```bash
python run.py
```

Выберите один из режимов:
1. **API сервер** - запуск веб-интерфейса
2. **Прямой запуск пайплайна** - обработка файла напрямую
3. **Тест кэша** - проверка состояния кэша

### API сервер

```bash
python src/api/main.py
```

API будет доступен по адресу: http://localhost:8000
Документация: http://localhost:8000/docs

### Прямой запуск

```bash
python src/api/main.py --direct --input data/input/example.txt --output data/output/result.json
```

## 📡 API Endpoints

### Основные endpoints

- `GET /` - информация о сервисе
- `GET /health` - проверка состояния системы
- `POST /process` - обработка одного документа
- `POST /process/batch` - пакетная обработка документов
- `GET /stats` - статистика системы
- `POST /cache/clear` - очистка кэша

### Пример запроса

```bash
curl -X POST "http://localhost:8000/process" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Ваш текст для обработки",
    "document_id": "doc_001"
  }'
```

## 🔧 Конфигурация этапов

### Включение/отключение этапов

В `config/config.yaml` можно настроить, какие этапы выполнять:

```yaml
pipeline:
  fragment_stages:
    linguistic_analysis: true
    simple_coreference: true
    simple_ellipsis: true
    text_update: true
    special_processing: true
    rule_based_actions: true
    entity_builder: true
    rule_based_roles: true
    # LLM этапы (требуют настройки бэкенда)
    llm_coreference: false
    llm_ellipsis: false
    llm_ner_extension: false
    llm_relations: false
    llm_roles: false
```

### Отладка

Для отладки можно принудительно перезапустить с определенного этапа:

```yaml
debug:
  force_restart_from_stage: "linguistic_analysis"
  verbose_logging: true
```

## 🗂 Структура проекта

```
document_processing_langgraph_pipeline/
├── src/
│   ├── api/                    # FastAPI приложение
│   ├── backends/               # LLM бэкенды
│   ├── cache/                  # Система кэширования
│   ├── fragment_models/        # Модели фрагментов
│   ├── pipeline/               # Основной пайплайн
│   ├── processing/             # Обработчики
│   ├── services/               # Сервисы
│   ├── stages/                 # Этапы обработки
│   └── utils/                  # Утилиты
├── config/                     # Конфигурационные файлы
├── data/                       # Данные (входные/выходные)
├── models/                     # Модели Slovnet
├── prompts/                    # Промпты для LLM
├── tests/                      # Тесты
└── run.py                      # Точка входа
```

## 🧪 Тестирование

```bash
python tests/run_tests.py
```

## 📊 Мониторинг и логирование

### Логи

Логи сохраняются в:
- `logs/pipeline.log` - основные логи
- `logs/pipeline_errors.log` - ошибки

### Статистика

```bash
curl http://localhost:8000/stats
```

Возвращает информацию о:
- Состоянии пайплайна
- Статистике кэша
- Конфигурации системы

## 🔄 Кэширование

Система использует двухуровневое кэширование:

1. **Redis** (основной) - для быстрого доступа
2. **Persistent in-memory** (fallback) - сохраняется на диск

Кэш автоматически переключается на fallback при недоступности Redis.

## 🌐 Поддержка SSH-туннелей

Для работы с удаленными LLM серверами поддерживаются SSH-туннели:

```yaml
backends:
  vllm:
    remote_host: "85.143.167.10"
    remote_port: 43986
    ssh_user: "user"
    ssh_password: "password"
    vllm_port: 8000
```

## 📝 Форматы данных

### Входные данные
- Текстовые файлы (.txt)
- JSON с полем `text`

### Выходные данные
- JSON с результатами обработки
- YAML (опционально)
- Текстовый формат (опционально)

## ⚙️ Настройка лингвистического анализа

```yaml
pipeline:
  linguistic_analysis:
    use_spacy: true
    use_slovnet: true
    slovnet_config: "config/model/slovnet.yaml"
    combine_results: true
```

## 🚨 Обработка ошибок

Система продолжает работу даже при ошибках в отдельных этапах. Все ошибки логируются и возвращаются в ответе API.

## 📈 Производительность

- Поддержка пакетной обработки
- Кэширование промежуточных результатов
- Параллельная обработка фрагментов
- Настраиваемые таймауты и retry логика

## 🔧 Разработка

### Добавление нового этапа

1. Создайте класс этапа в `src/stages/`
2. Наследуйтесь от `BaseStage` или `BaseFragmentStage`
3. Добавьте этап в конфигурацию
4. Обновите граф в `src/pipeline/graph.py`

### Добавление нового бэкенда

1. Создайте класс бэкенда в `src/backends/`
2. Наследуйтесь от `BaseBackend`
3. Реализуйте методы `generate()` и `generate_single()`
4. Добавьте конфигурацию в `config.yaml`

## 📄 Лицензия

Проект разработан для внутреннего использования.

## 🤝 Поддержка

Для вопросов и предложений обращайтесь к команде разработки.

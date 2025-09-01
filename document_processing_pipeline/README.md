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
3. **topic_fragmentation** - деление на тематические фрагменты с использованием LLM
4. **linguistic_analysis** - лингвистический анализ
5. **semantic_roles** - анализ семантических ролей
6. **llm_processing** - LLM обработка

### Кэширование
- **Redis** (основной) - для продакшена
- **Persistent in-memory** (fallback) - автоматически при недоступности Redis
- **Автоматическое сохранение** между запусками программы

## 📁 Структура проекта

```
document_processing_pipeline/
├── src/
│   ├── api/           # FastAPI приложение
│   ├── backends/      # LLM бэкенды (vLLM, Ollama, LlamaCPP)
│   ├── cache/         # Менеджер кэширования
│   ├── config/        # Конфигурация
│   ├── models/        # Pydantic модели
│   ├── pipeline/      # LangGraph пайплайн
│   ├── processing/    # Обработчики (LLM, структура)
│   ├── stages/        # Этапы обработки
│   └── utils/         # Утилиты (SSH туннели)
├── config/            # Конфигурационные файлы
├── data/              # Данные для тестирования
├── cache/             # Persistent кэш
├── logs/              # Логи приложения
└── tests/             # Тесты
```

## ⚙️ Конфигурация

Основные настройки в `config/config.yaml`:
- API настройки (хост, порт)
- Кэширование (Redis, TTL)
- Бэкенды (VLLM, Ollama, LlamaCPP) с поддержкой SSH туннелей
- Этапы пайплайна (включение/отключение)
- Логирование

### SSH туннели для LLM
Для подключения к удаленным LLM серверам через SSH:
```yaml
vllm:
  remote_host: "your-server.com"
  ssh_user: "user"
  ssh_password: "password"
  vllm_port: 8000
  # ... другие параметры
```

## 🔧 Разработка

### Добавление нового этапа
1. Создать класс в `src/stages/`
2. Унаследовать от `BaseStage`
3. Реализовать метод `process()`
4. Добавить в `pipeline/graph.py`
5. Создать метод-заглушку `_should_run_{stage_name}` для условных переходов

### Архитектура условных переходов
Пайплайн использует условные переходы для пропуска этапов, данные которых уже есть в кэше:
- `_should_run_structure_extraction` - проверяет наличие структуры
- `_should_run_topic_fragmentation` - проверяет наличие тематических фрагментов
- `_should_run_linguistic_analysis` - проверяет наличие лингвистического анализа
- `_should_run_semantic_roles` - проверяет наличие семантических ролей
- `_should_use_llm` - определяет необходимость LLM обработки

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

### SSH туннели не работают
Проверьте:
- Доступность SSH сервера
- Правильность учетных данных
- Настройки файрвола
- Логи в `logs/pipeline.log`

### Ошибки импорта
Убедитесь, что запускаете из правильной директории:
```bash
cd document_processing_pipeline
python src/api/main.py
```

### Этапы выполняются повторно
Проверьте кэш:
- Убедитесь, что данные сохраняются в кэш
- Проверьте ключи кэша в `cache/persistent_cache.json`
- Используйте `compute_cache_key.py` для отладки ключей

## 📈 Мониторинг

- Логи в реальном времени
- Статистика кэша
- Метрики производительности
- Состояние этапов пайплайна

## 🆕 Новые возможности

### Тематическая фрагментация
- Автоматическое деление документов на тематические фрагменты
- Использование LLM для анализа семантической связанности
- Кэширование результатов для ускорения повторной обработки

### Улучшенная архитектура
- Модульная структура этапов обработки
- Условные переходы для оптимизации производительности
- Singleton паттерн для LLM бэкендов и процессоров

### SSH туннели
- Безопасное подключение к удаленным LLM серверам
- Автоматическое управление SSH соединениями
- Поддержка Windows и Linux окружений

## 🔧 **Отладка и управление кэшем**

### **Утилита отладки**

Для управления кэшем и отладки пайплайна используйте утилиту `debug_tools.py`:

```bash
# Показать статус кэша
python src/utils/debug_tools.py --status

# Очистить весь кэш
python src/utils/debug_tools.py --clear

# Принудительный перезапуск с определенного этапа
python src/utils/debug_tools.py --restart-stage "linguistic_analysis"

# Принудительный перезапуск обработки фрагментов
python src/utils/debug_tools.py --restart-fragments

# Сброс настроек отладки
python src/utils/debug_tools.py --reset-debug

# Показать настройки отладки
python src/utils/debug_tools.py --show-debug
```

### **Настройки отладки в config.yaml**

```yaml
debug:
  force_restart_from_stage: null  # null = использовать кэш, или название этапа для принудительного перезапуска
  force_restart_fragments: false  # Принудительно перезапустить обработку фрагментов
  skip_fragment_cache: false      # Пропустить кэш фрагментов
  verbose_logging: true           # Подробное логирование
```

### **Примеры использования**

**1. Принудительный перезапуск с этапа лингвистического анализа:**
```bash
python src/utils/debug_tools.py --restart-stage "linguistic_analysis"
```

**2. Перезапуск только обработки фрагментов:**
```bash
python src/utils/debug_tools.py --restart-fragments
```

**3. Очистка кэша и полный перезапуск:**
```bash
python src/utils/debug_tools.py --clear
python src/utils/debug_tools.py --reset-debug
```

### **Умное кэширование**

Система автоматически:
- ✅ Кэширует результаты обработки фрагментов на уровне документа
- ✅ Пропускает повторную обработку фрагментов при наличии кэша
- ✅ Позволяет принудительный перезапуск для отладки
- ✅ Сохраняет иерархическую структуру с результатами анализа

### **Логика кэширования фрагментов**

**Условия использования кэша:**
1. **Фрагмент не фиксирован** в конфигурации отладки
2. **Все фрагменты обработаны** на текущем этапе (processed_fragments == total_fragments)
3. **Нет ошибок** в кэшированных результатах
4. **Не указан принудительный перезапуск** с этапа или он позже текущего

**В противном случае** - повторяется обработка всех фрагментов текущего этапа.

### **Отладка конкретного фрагмента**

```bash
# Отладка фрагмента 5 в секции 1, подсекции 2
python src/utils/debug_tools.py --debug-fragment 1 2 null 5

# Отладка любого фрагмента в секции 1
python src/utils/debug_tools.py --debug-fragment 1 null null null

# Отладка конкретного фрагмента (только номер фрагмента)
python src/utils/debug_tools.py --debug-fragment null null null 10

# Отключить отладку фрагмента
python src/utils/debug_tools.py --disable-debug-fragment
```

**В конфигурации:**
```yaml
debug:
  debug_fragment:
    enabled: true
    section_number: 1        # Номер раздела (null = любой)
    subsection_number: 2     # Номер подраздела (null = любой)
    subsubsection_number: null  # Номер подподраздела (null = любой)
    fragment_number: 5       # Номер фрагмента (null = любой)
``` 
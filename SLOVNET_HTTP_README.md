# HTTP Сервер Slovnet

Этот проект предоставляет HTTP сервер для работы со Slovnet и соответствующий бэкенд для вашего семантического анализатора.

## Архитектура

### Прямое подключение
```
┌─────────────────┐    HTTP    ┌─────────────────┐
│   Ваш проект    │ ──────────► │  Slovnet Server │
│ (semantic_analyzer) │          │  (удаленная     │
│                 │            │   станция)      │
└─────────────────┘            └─────────────────┘
```

### Подключение через SSH-туннель
```
┌───────────────┐  SSH  ┌────────────────┐    ┌────────────────┐
│  Ваш проект   ├───────►  Remote Host   │    │ Slovnet Server │
│(SSH-клиент)   │       │ (SSH-сервер)   ├────►│  (localhost)   │
└───────────────┘       └────────────────┘    └────────────────┘
```

## Настройка

### 1. На удаленной станции (с GPU)

#### Установка зависимостей
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install slovnet navec ipymarkup conllu
```

#### Запуск сервера
```bash
# Скопируйте файлы на удаленную станцию
python slovnet_server.py --host 0.0.0.0 --port 8080
```
**Важно:** Для подключения через SSH-туннель сервер может слушать `localhost:8080`. Для прямого подключения используйте `0.0.0.0`.

**Параметры запуска:**
- `--host`: IP адрес для привязки (0.0.0.0 для всех интерфейсов)
- `--port`: Порт сервера (по умолчанию 8080)
- `--navec-path`: Путь к модели Navec
- `--syntax-path`: Путь к модели Syntax

#### Проверка работы сервера
```bash
# Проверка здоровья
curl http://localhost:8080/health

# Тест анализа
curl -X POST http://localhost:8080/ \
  -H "Content-Type: application/json" \
  -d '{"text": "Привет, мир!"}'
```

### 2. В вашем проекте

#### Обновление конфигурации
Измените `config/app/get_conllu_http.yaml`:

**Для прямого подключения:**
```yaml
model:
  name: "slovnet_http"
  backend:
    type: "slovnet_http"
    params:
      server_url: "http://IP_УДАЛЕННОЙ_СТАНЦИИ:8080"
      timeout: 30
      max_retries: 3
```

**Для подключения через SSH-туннель:**
```yaml
model:
  backend:
    params:
      server_url: "http://localhost:8080" # URL на удаленной машине
      ssh_host: "IP_УДАЛЕННОЙ_СТАНЦИИ"
      ssh_port: 22
      ssh_user: "your_user"
      ssh_password: "your_password"
      local_port: 8081 # Локальный порт для туннеля
```
Бэкенд автоматически установит туннель и будет обращаться к `http://localhost:8081`.

#### Запуск с HTTP бэкендом
```bash
python src/main.py --config config/app/get_conllu_http.yaml
```

## API Сервера

### POST /
Анализирует текст и возвращает синтаксическую структуру.

**Запрос:**
```json
{
  "text": "Текст для анализа"
}
```

**Ответ:**
```json
{
  "text": "Текст для анализа",
  "sentences": [
    {
      "tokens": [
        {
          "id": 1,
          "text": "Текст",
          "lemma": "текст",
          "pos": "NOUN",
          "feats": "Animacy=Inan|Case=Nom|Gender=Masc|Number=Sing",
          "head_id": 2,
          "deprel": "nsubj"
        }
      ]
    }
  ]
}
```

### GET /health
Проверка здоровья сервера.

**Ответ:**
```json
{
  "status": "healthy",
  "models_loaded": true
}
```

## Тестирование

### Тест сервера
```bash
python test_slovnet_server.py --server http://IP_СЕРВЕРА:8080
```

### Тест с пользовательским текстом
```bash
python test_slovnet_server.py --server http://IP_СЕРВЕРА:8080 --text "Ваш текст для анализа"
```

## Безопасность

⚠️ **Важно:** Сервер по умолчанию принимает подключения со всех интерфейсов (0.0.0.0). Для продакшена:

1. Настройте файрвол
2. Используйте HTTPS
3. Добавьте аутентификацию
4. Ограничьте доступ по IP

## Мониторинг

Сервер логирует:
- Загрузку моделей
- Входящие запросы
- Ошибки обработки
- Время выполнения

Логи выводятся в stdout и содержат временные метки.

## Устранение неполадок

### Сервер не запускается
1. Проверьте наличие моделей
2. Убедитесь, что порт свободен
3. Проверьте права доступа к файлам

### Ошибки подключения
1. Проверьте IP и порт
2. Убедитесь, что файрвол разрешает подключения
3. Проверьте сетевую доступность

### Медленная работа
1. Убедитесь, что используется GPU
2. Проверьте размер моделей
3. Мониторьте использование ресурсов

## Производительность

- **GPU**: Рекомендуется для быстрой работы
- **RAM**: Минимум 4GB для моделей
- **Сеть**: Стабильное соединение для HTTP запросов
- **Batch processing**: Сервер обрабатывает запросы последовательно

## Примеры использования

### Python
```python
import requests

response = requests.post(
    "http://server:8080/",
    json={"text": "Анализируемый текст"},
    timeout=30
)
result = response.json()
```

### cURL
```bash
curl -X POST http://server:8080/ \
  -H "Content-Type: application/json" \
  -d '{"text": "Текст для анализа"}' \
  | jq '.'
```

### JavaScript
```javascript
fetch('http://server:8080/', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({text: 'Текст для анализа'})
})
.then(response => response.json())
.then(data => console.log(data));
``` 
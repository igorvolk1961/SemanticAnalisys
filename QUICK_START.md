# Быстрый старт: HTTP Сервер Slovnet

## 1. На удаленной станции (GPU)

### Установка
```bash
# Установите PyTorch с GPU поддержкой
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Установите Slovnet и зависимости
pip install slovnet navec ipymarkup conllu
```

### Запуск сервера
```bash
# Скопируйте slovnet_server.py на удаленную станцию
python slovnet_server.py --host 0.0.0.0 --port 8080
```

### Проверка
```bash
curl http://localhost:8080/health
```

## 2. В вашем проекте

### Обновите конфигурацию
В файле `config/app/get_conllu_http.yaml` измените:
```yaml
server_url: "http://IP_УДАЛЕННОЙ_СТАНЦИИ:8080"
```

### Запуск
```bash
python run_http_slovnet.py
```

## 3. Тестирование

```bash
# Тест сервера
python test_slovnet_server.py --server http://IP_СЕРВЕРА:8080

# Тест с текстом
python test_slovnet_server.py --server http://IP_СЕРВЕРА:8080 --text "Привет, мир!"
```

## Файлы

- `slovnet_server.py` - HTTP сервер для удаленной станции
- `test_slovnet_server.py` - тестирование сервера
- `run_http_slovnet.py` - запуск вашего приложения с HTTP бэкендом
- `config/app/get_conllu_http.yaml` - конфигурация для HTTP бэкенда
- `src/core/backends/slovnet_http_backend.py` - HTTP бэкенд

## Устранение проблем

1. **Сервер не запускается**: Проверьте наличие моделей в папке `models/`
2. **Ошибка подключения**: Проверьте IP адрес и порт
3. **Медленная работа**: Убедитесь, что используется GPU

Подробная документация: `SLOVNET_HTTP_README.md` 
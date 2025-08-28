# Настройка SSH-туннеля для подключения к удаленному LLM серверу

## Обзор

SSH-туннель позволяет подключаться к удаленному серверу с LLM через безопасное SSH-соединение. Это особенно полезно, когда LLM сервер находится за файрволом или в приватной сети.

## Требования

1. **SSH клиент** - должен быть установлен в системе
2. **winpty** - для Windows (устанавливается автоматически с Git Bash)
3. **Доступ к удаленному серверу** по SSH

## Настройка конфигурации

### 1. Отредактируйте `config/config.yaml`

Раскомментируйте и заполните SSH параметры:

```yaml
backends:
  type: "vllm"
  vllm:
    base_url: "http://localhost:8000/v1"
    model: "llama-2-7b"
    api_key: "EMPTY"
    timeout: 300
    max_retries: 3
    
    # SSH tunnel configuration
    remote_host: "your-server.com"        # Ваш сервер
    remote_port: 22                       # SSH порт (обычно 22)
    ssh_user: "username"                  # SSH пользователь
    ssh_password: "password"              # SSH пароль
    vllm_port: 8000                       # Порт vLLM на удаленном сервере
```

### 2. Или используйте пример конфигурации

Скопируйте `config/config_ssh_example.yaml` в `config/config.yaml` и отредактируйте параметры.

## Параметры SSH-туннеля

| Параметр | Описание | Пример |
|----------|----------|---------|
| `remote_host` | Адрес удаленного сервера | `"192.168.1.100"` или `"server.example.com"` |
| `remote_port` | SSH порт на удаленном сервере | `22` (по умолчанию) |
| `ssh_user` | Имя пользователя для SSH | `"ubuntu"`, `"root"` |
| `ssh_password` | Пароль для SSH | `"mypassword"` |
| `vllm_port` | Порт vLLM на удаленном сервере | `8000` (по умолчанию) |
| `pre_password_delay` | Задержка перед вводом пароля (сек) | `4` (по умолчанию) |
| `post_password_delay` | Задержка после ввода пароля (сек) | `10` (по умолчанию) |
| `connection_timeout` | Таймаут подключения к туннелю (сек) | `5` (по умолчанию) |
| `retry_delay` | Задержка между попытками подключения (сек) | `3` (по умолчанию) |
| `max_attempts` | Максимальное количество попыток подключения | `5` (по умолчанию) |

## Как это работает

1. **Инициализация**: При запуске бэкенда проверяется наличие `remote_host`
2. **Создание туннеля**: Если указан `remote_host`, создается SSH-туннель
3. **Проброс портов**: Локальный порт `vllm_port` пробрасывается на удаленный сервер
4. **Подключение**: Бэкенд подключается к `localhost:vllm_port` вместо удаленного сервера
5. **Автоматическое закрытие**: Туннель автоматически закрывается при завершении работы

## Пример работы

```bash
# Без SSH-туннеля (прямое подключение)
curl http://remote-server:8000/v1/chat/completions

# С SSH-туннелем (через localhost)
curl http://localhost:8000/v1/chat/completions
```

## Безопасность

- **Пароли**: Храните пароли в переменных окружения или используйте SSH-ключи
- **Шифрование**: Все данные передаются через зашифрованное SSH-соединение
- **Локальный доступ**: Туннель доступен только локально (127.0.0.1)

## Переменные окружения (рекомендуется)

Для безопасности используйте переменные окружения:

```bash
export SSH_HOST="your-server.com"
export SSH_USER="username"
export SSH_PASSWORD="password"
export VLLM_PORT="8000"
```

И в конфигурации:

```yaml
vllm:
  remote_host: "${SSH_HOST}"
  ssh_user: "${SSH_USER}"
  ssh_password: "${SSH_PASSWORD}"
  vllm_port: "${VLLM_PORT}"
```

## Устранение неполадок

### Ошибка "SSH authentication failed"
- Проверьте правильность `ssh_user` и `ssh_password`
- Убедитесь, что SSH доступен на удаленном сервере
- Проверьте, что пользователь имеет права на подключение

### Ошибка "SSH tunnel is not responding"
- Проверьте, что порт `vllm_port` открыт на удаленном сервере
- Убедитесь, что vLLM сервер запущен на удаленном сервере
- Проверьте файрвол на удаленном сервере

### Ошибка "Connection refused"
- Убедитесь, что SSH сервер запущен на `remote_host:remote_port`
- Проверьте сетевое подключение к удаленному серверу

## Логирование

SSH-туннель подробно логирует процесс подключения:

```
INFO | Инициализация SSH-туннеля к your-server.com
INFO | Starting SSH tunnel: localhost:8000 -> your-server.com:8000
INFO | SSH command: ssh -v -o StrictHostKeyChecking=no ...
INFO | Password prompt detected, sending password
INFO | SSH authentication appears successful
INFO | SSH tunnel connection verified on port 8000
INFO | SSH-туннель установлен. URL: http://localhost:8000/v1
```

## Альтернативы

Если SSH-туннель не подходит, рассмотрите:

1. **VPN подключение** к приватной сети
2. **Проброс портов** через файрвол
3. **Обратный прокси** (nginx, Apache)
4. **Локальный LLM сервер** (Ollama, LlamaCPP)

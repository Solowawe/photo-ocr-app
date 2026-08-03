#!/bin/bash
# ============================================================
# Скрипт деплоя Photo OCR App на Linux-сервер
# Использование:
#   1. Загрузить файлы проекта на сервер (SCP/SFTP/Git)
#   2. Запустить: bash deploy.sh
# ============================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_NAME="photo-ocr-app"
DOMAIN="relaxdev.ru"
PORT=5050
USER="www-data"

echo "============================================"
echo "  Деплой $PROJECT_NAME"
echo "  Домен: $DOMAIN"
echo "  Директория: $PROJECT_DIR"
echo "============================================"

# 1. Создаём виртуальное окружение, если нет
if [ ! -d "$PROJECT_DIR/venv" ]; then
    echo "[1/7] Создание виртуального окружения..."
    python3 -m venv "$PROJECT_DIR/venv"
else
    echo "[1/7] Виртуальное окружение уже существует"
fi

# 2. Активируем и устанавливаем зависимости
echo "[2/7] Установка зависимостей..."
source "$PROJECT_DIR/venv/bin/activate"
pip install --upgrade pip
pip install -r "$PROJECT_DIR/requirements.txt"

# 3. Создаём директории для uploads и results
echo "[3/7] Создание директорий..."
mkdir -p "$PROJECT_DIR/uploads"
mkdir -p "$PROJECT_DIR/results"
chmod 755 "$PROJECT_DIR/uploads"
chmod 755 "$PROJECT_DIR/results"

# 4. Создаём .env файл с конфигурацией (если нет)
if [ ! -f "$PROJECT_DIR/.env" ]; then
    echo "[4/7] Создание .env файла..."
    cat > "$PROJECT_DIR/.env" << 'ENVEOF'
# Настройки для production
FLASK_ENV=production
SECRET_KEY=change-this-to-random-secret-key
ENVEOF
    echo "  ВНИМАНИЕ: Отредактируйте .env и файлы yandex_config.json, yandex_gpt_config.json!"
else
    echo "[4/7] .env файл уже существует"
fi

# 5. Создаём systemd-сервис
echo "[5/7] Создание systemd-сервиса..."
SERVICE_FILE="/etc/systemd/system/$PROJECT_NAME.service"

if [ ! -f "$SERVICE_FILE" ]; then
    sudo bash -c "cat > $SERVICE_FILE" << SERVICEEOF
[Unit]
Description=Photo OCR App (Flask + Gunicorn)
After=network.target

[Service]
User=$USER
Group=$USER
WorkingDirectory=$PROJECT_DIR
Environment="PATH=$PROJECT_DIR/venv/bin"
ExecStart=$PROJECT_DIR/venv/bin/gunicorn wsgi:app \\
    --workers 4 \\
    --worker-class sync \\
    --timeout 120 \\
    --bind 127.0.0.1:$PORT \\
    --access-logfile $PROJECT_DIR/access.log \\
    --error-logfile $PROJECT_DIR/error.log \\
    --log-level info
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
SERVICEEOF
    echo "  Сервис создан: $SERVICE_FILE"
else
    echo "  Сервис уже существует: $SERVICE_FILE"
fi

# 6. Создаём конфиг Nginx
echo "[6/7] Создание конфига Nginx..."
NGINX_CONF="/etc/nginx/sites-available/$PROJECT_NAME"

if [ ! -f "$NGINX_CONF" ]; then
    sudo bash -c "cat > $NGINX_CONF" << NGINXEOF
server {
    listen 80;
    server_name $DOMAIN www.$DOMAIN;

    # Максимальный размер загружаемого файла (20 MB)
    client_max_body_size 20M;

    location / {
        proxy_pass http://127.0.0.1:$PORT;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 120s;
        proxy_send_timeout 120s;
    }

    location /static/ {
        alias $PROJECT_DIR/static/;
        expires 7d;
        add_header Cache-Control "public, immutable";
    }

    location /uploads/ {
        alias $PROJECT_DIR/uploads/;
        internal;  # Не отдавать напрямую извне
    }

    location /results/ {
        alias $PROJECT_DIR/results/;
        internal;  # Не отдавать напрямую извне
    }

    # Сжатие
    gzip on;
    gzip_types text/plain text/css application/json application/javascript text/xml application/xml text/javascript image/svg+xml;
    gzip_min_length 1000;
    gzip_vary on;
}
NGINXEOF
    echo "  Конфиг Nginx создан: $NGINX_CONF"
    
    # Включаем сайт
    if [ ! -f "/etc/nginx/sites-enabled/$PROJECT_NAME" ]; then
        sudo ln -s "$NGINX_CONF" "/etc/nginx/sites-enabled/$PROJECT_NAME"
        echo "  Сайт включён"
    fi
else
    echo "  Конфиг Nginx уже существует: $NGINX_CONF"
fi

# 7. Запускаем сервисы
echo "[7/7] Запуск сервисов..."

# Проверка конфига Nginx
sudo nginx -t && echo "  Nginx: конфиг OK" || echo "  Nginx: ошибка в конфиге!"

# Перезапуск Nginx
sudo systemctl reload nginx || sudo systemctl restart nginx
echo "  Nginx: перезапущен"

# Включаем и запускаем наш сервис
sudo systemctl daemon-reload
sudo systemctl enable "$PROJECT_NAME"
sudo systemctl restart "$PROJECT_NAME"
echo "  $PROJECT_NAME: запущен"

echo ""
echo "============================================"
echo "  Деплой завершён!"
echo "  Проверьте статус: sudo systemctl status $PROJECT_NAME"
echo "  Логи: journalctl -u $PROJECT_NAME -f"
echo "  Сайт: http://$DOMAIN"
echo "============================================"
echo ""
echo "  НЕ ЗАБУДЬТЕ:"
echo "  1. Настроить SSL (certbot): sudo certbot --nginx -d $DOMAIN -d www.$DOMAIN"
echo "  2. Отредактировать yandex_config.json и yandex_gpt_config.json"
echo "  3. Проверить .env файл"
echo "============================================"
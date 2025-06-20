#!/usr/bin/env python3
"""
Простой HTTP сервер для работы со Slovnet
Запускается на удаленной станции с GPU
"""

import json
import logging
from typing import Dict, List, Any, Optional
from http.server import HTTPServer, BaseHTTPRequestHandler
from slovnet import Syntax
from navec import Navec
import os

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SlovnetHandler(BaseHTTPRequestHandler):
    """HTTP обработчик для Slovnet запросов"""
    
    def __init__(self, *args, syntax_model=None, navec_model=None, **kwargs):
        self.syntax_model = syntax_model
        self.navec_model = navec_model
        super().__init__(*args, **kwargs)
    
    def do_POST(self):
        """Обработка POST запросов"""
        try:
            # Читаем данные запроса
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            # Парсим JSON
            request_data = json.loads(post_data.decode('utf-8'))
            
            # Извлекаем текст для анализа
            text = request_data.get('text', '')
            if not text:
                self._send_error_response(400, "Missing 'text' field in request")
                return
            
            # Выполняем синтаксический анализ
            result = self._analyze_text(text)
            
            # Отправляем результат
            self._send_success_response(result)
            
        except json.JSONDecodeError:
            self._send_error_response(400, "Invalid JSON in request body")
        except Exception as e:
            logger.error(f"Error processing request: {e}")
            self._send_error_response(500, f"Internal server error: {str(e)}")
    
    def do_GET(self):
        """Обработка GET запросов для проверки здоровья сервера"""
        if self.path == '/health':
            self._send_success_response({"status": "healthy", "models_loaded": True})
        else:
            self._send_error_response(404, "Not found")
    
    def _analyze_text(self, text: str) -> Dict[str, Any]:
        """Выполняет синтаксический анализ текста"""
        try:
            # Анализируем текст
            markup = self.syntax_model(text)
            
            # Преобразуем результат в удобный формат
            result = {
                "text": text,
                "sentences": []
            }
            
            for sent in markup:
                sentence = {
                    "tokens": []
                }
                
                for token in sent:
                    token_data = {
                        "id": token.id,
                        "text": token.text,
                        "lemma": token.lemma,
                        "pos": token.pos,
                        "feats": token.feats,
                        "head_id": token.head_id,
                        "deprel": token.deprel
                    }
                    sentence["tokens"].append(token_data)
                
                result["sentences"].append(sentence)
            
            return result
            
        except Exception as e:
            logger.error(f"Error analyzing text: {e}")
            raise
    
    def _send_success_response(self, data: Dict[str, Any]):
        """Отправляет успешный ответ"""
        response = json.dumps(data, ensure_ascii=False, indent=2)
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        self.wfile.write(response.encode('utf-8'))
    
    def _send_error_response(self, status_code: int, message: str):
        """Отправляет ответ с ошибкой"""
        response = json.dumps({
            "error": message,
            "status_code": status_code
        }, ensure_ascii=False)
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(response.encode('utf-8'))
    
    def log_message(self, format, *args):
        """Переопределяем логирование для более информативных сообщений"""
        logger.info(f"{self.address_string()} - {format % args}")


def create_handler_class(syntax_model, navec_model):
    """Создает класс обработчика с загруженными моделями"""
    class Handler(SlovnetHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, syntax_model=syntax_model, navec_model=navec_model, **kwargs)
    return Handler


def load_models():
    """Загружает модели Slovnet и Navec"""
    logger.info("Loading models...")
    
    # Пути к моделям (измените на ваши пути)
    navec_path = "/home/user/slovnet_models/navec_news_v1_1B_250K_300d_100q.tar"
    syntax_path = "/home/user/slovnet_models/slovnet_syntax_news_v1.tar"
    
    # Проверяем существование файлов
    if not os.path.exists(navec_path):
        raise FileNotFoundError(f"Navec model not found: {navec_path}")
    if not os.path.exists(syntax_path):
        raise FileNotFoundError(f"Syntax model not found: {syntax_path}")
    
    try:
        # Загружаем Navec модель
        logger.info("Loading Navec model...")
        navec = Navec.load(navec_path)
        logger.info("Navec model loaded successfully")
        
        # Загружаем Syntax модель
        logger.info("Loading Syntax model...")
        syntax = Syntax.load(syntax_path, vocab=navec)
        logger.info("Syntax model loaded successfully")
        
        return syntax, navec
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise


def main():
    """Основная функция запуска сервера"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Slovnet HTTP Server')
    parser.add_argument('--host', default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=8001, help='Port to bind to (default: 8001)')
    parser.add_argument('--navec-path', default='/home/user/slovnet_models/navec_news_v1_1B_250K_300d_100q.tar',
                       help='Path to Navec model')
    parser.add_argument('--syntax-path', default='/home/user/slovnet_models/slovnet_syntax_news_v1.tar',
                       help='Path to Syntax model')
    
    args = parser.parse_args()
    
    try:
        # Загружаем модели
        syntax_model, navec_model = load_models()
        
        # Создаем обработчик
        HandlerClass = create_handler_class(syntax_model, navec_model)
        
        # Создаем сервер
        server = HTTPServer((args.host, args.port), HandlerClass)
        
        logger.info(f"Slovnet server starting on {args.host}:{args.port}")
        logger.info("Available endpoints:")
        logger.info("  POST / - Analyze text (send JSON with 'text' field)")
        logger.info("  GET  /health - Health check")
        
        # Запускаем сервер
        server.serve_forever()
        
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main()) 
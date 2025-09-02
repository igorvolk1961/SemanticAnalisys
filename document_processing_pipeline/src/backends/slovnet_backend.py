import asyncio
from typing import Dict, Any
from ....src.core.backends.base_backend import BaseBackend
from loguru import logger


class SlovnetBackend(BaseBackend):
    """Локальный бэкенд для работы с Slovnet"""
    
    def __init__(self, logging_config: dict, model_config: dict):
        super().__init__(logging_config, model_config)
        self.syntax_model = None
        self.navec_model = None
        self._init_models()
    
    def _init_models(self):
        """Инициализация локальных моделей Slovnet"""
        try:
            from slovnet import Syntax
            from navec import Navec
            
            # Загружаем модели (используем встроенные пути)
            try:
                self.navec_model = Navec.load('slovnet/navec_news_v1_1B_250K_300d_100q.tar')
                self.syntax_model = Syntax.load('slovnet/syntax_news_v1_1.tar')
                logger.info("Slovnet модели загружены успешно")
            except Exception as e:
                logger.warning(f"Не удалось загрузить встроенные модели Slovnet: {e}")
                # Пытаемся загрузить из указанных путей
                navec_path = self.model_config.get('navec_path')
                syntax_path = self.model_config.get('syntax_path')
                
                if navec_path and syntax_path:
                    try:
                        self.navec_model = Navec.load(navec_path)
                        self.syntax_model = Syntax.load(syntax_path)
                        logger.info(f"Slovnet модели загружены из указанных путей")
                    except Exception as e2:
                        logger.error(f"Не удалось загрузить модели Slovnet: {e2}")
                        self.syntax_model = None
                        self.navec_model = None
                else:
                    logger.error("Не указаны пути к моделям Slovnet")
                    self.syntax_model = None
                    self.navec_model = None
                    
        except ImportError as e:
            logger.error(f"Slovnet не установлен: {e}")
            self.syntax_model = None
            self.navec_model = None

    async def process_text(self, text: str) -> str:
        """Обрабатывает текст через локальный Slovnet и возвращает результат в CoNLL-U формате"""
        if not self.syntax_model:
            raise RuntimeError("Slovnet модель не инициализирована")
        
        try:
            # Анализируем текст
            markup = self.syntax_model(text)
            
            # Конвертируем в CoNLL-U формат
            conllu_lines = []
            
            for sent in markup:
                for token in sent:
                    # Формат CoNLL-U: ID, FORM, LEMMA, UPOS, XPOS, FEATS, HEAD, DEPREL, DEPS, MISC
                    conllu_line = f"{token.id}\t{token.text}\t{token.lemma}\t{token.pos}\t{token.pos}\t_\t{token.head_id}\t{token.deprel}\t_\t_"
                    conllu_lines.append(conllu_line)
                conllu_lines.append("")  # Пустая строка между предложениями
            
            return "\n".join(conllu_lines)
            
        except Exception as e:
            logger.error(f"Ошибка анализа Slovnet: {e}")
            raise

    async def run_request(self, text: str, **kwargs) -> str:
        """Адаптер для совместимости с HTTP интерфейсом"""
        return await self.process_text(text)

    async def generate(self, prompts: list[str], **kwargs) -> list[dict]:
        """Адаптер для совместимости с BatchProcessor"""
        results = []
        for prompt in prompts:
            try:
                conllu_result = await self.process_text(prompt)
                results.append({
                    "text": prompt,
                    "conllu": conllu_result,
                    "success": True
                })
            except Exception as e:
                results.append({
                    "text": prompt,
                    "error": str(e),
                    "success": False
                })
        return results

    @classmethod
    def from_config(cls, logging_config: Dict[str, Any], model_config: Dict[str, Any]) -> 'SlovnetBackend':
        """Create backend instance from config"""
        return cls(logging_config=logging_config, model_config=model_config)            

import json
from ipymarkup import show_span_box_markup
from navec import Navec
from slovnet import Syntax, Morph
from conllu import parse as parse_conllu
from typing import List, Dict, Any
import asyncio
from loguru import logger

from core.backends.base_backend import BaseBackend
from core.config.model_config import ModelConfig, SlovnetConfig


class SlovnetBackend(BaseBackend):
    """Бэкенд для синтаксического анализатора Slovnet"""
    
    @classmethod
    def from_config(cls, model_config: ModelConfig) -> 'SlovnetBackend':
        return cls(model_config)

    def __init__(self, model_config: ModelConfig):
        super().__init__(logging_config={}, model_config=model_config.dict())
        if not model_config.slovnet:
            raise ValueError("Slovnet config not found in model config")
        self.slovnet_config = model_config.slovnet
        self.request_metrics = {}
        self._initialize_client()

    def _initialize_client(self):
        navec = Navec.load(self.slovnet_config.navec_path)
        self.morph = Morph.load(self.slovnet_config.morph_path, batch_size=256)
        self.syntax = Syntax.load(self.slovnet_config.syntax_path)
        self.syntax.navec = navec

    async def generate(self, prompts: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Generates responses for a batch of prompts by running syntax analysis.
        This method acts as an adapter for the BatchProcessor.
        """
        results = []
        for text in prompts:
            try:
                # run_request is synchronous in the original implementation,
                # but we call it from an async method.
                # Consider running in a thread pool if it becomes a bottleneck.
                content = await self.run_request(text, **kwargs)
                results.append({
                    "choices": [{"message": {"content": content}}],
                    "success": True
                })
            except Exception as e:
                logger.error(f"Slovnet processing failed for text: '{text[:50]}...': {e}")
                results.append({"error": str(e), "success": False})
        return results

    async def run_request(self, text: str, **kwargs) -> str:
        logger.debug(f"Slovnet received text (type: {type(text)}): '{text[:500]}...'")
        try:
            markup = self.syntax(text)
        except Exception as e:
            logger.error(f"Slovnet processing failed for text: '{text[:500]}...'")
            logger.exception(e)
            raise
        conllu_text = markup.as_conllu
        
        # Парсинг CoNLL-U текста
        sentences = parse_conllu(conllu_text)
        
        # Преобразование в JSON
        output = []
        for sentence in sentences:
            sent_data = {
                "metadata": sentence.metadata,
                "tokens": [dict(token) for token in sentence]
            }
            output.append(sent_data)
            
        return json.dumps(output, indent=2, ensure_ascii=False)

    def get_model_name(self) -> str:
        return "slovnet"

    def show_syntax_tree(self, text: str):
        markup = self.syntax(text)
        spans = [(token.start, token.stop, token.rel) for token in markup.tokens]
        text_ = " ".join(token.text for token in markup.tokens)
        show_span_box_markup(text_, spans)

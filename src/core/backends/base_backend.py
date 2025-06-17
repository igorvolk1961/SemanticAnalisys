from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Type
import json5
import re
from dataclasses import dataclass
import aiohttp
import asyncio
from loguru import logger
import logging

@dataclass
class VerificationResult:
    is_valid: bool
    error_message: Optional[str] = None
    raw_response: Optional[str] = None
    correction_errors: Optional[Dict] = None

class BaseBackend(ABC):
    def __init__(self, logging_config: Dict[str, Any], model_config: Dict[str, Any]):
        self.logging_config = logging_config
        self.model_config = model_config
        self.session = None
        self.async_session = None

    @classmethod
    @abstractmethod
    def from_config(cls, logging_config: Dict[str, Any], model_config: Dict[str, Any]) -> 'BaseBackend':
        """Create backend instance from config"""
        pass

    @abstractmethod
    async def generate(self, prompts: List[str]) -> List[Dict]:
        """Generate responses for a batch of prompts"""
        pass

    async def _ensure_async_session(self):
        """Ensure async session is initialized"""
        if self.async_session is None:
            self.async_session = aiohttp.ClientSession()

    async def close(self):
        """Close all sessions"""
        if self.session:
            self.session.close()
            self.session = None
        if self.async_session:
            await self.async_session.close()
            self.async_session = None

    async def verify_parsed_response(self, prompt: str, llm_response: Dict, validation_rules_path: str) -> VerificationResult:
        """Verify parsed response using validation rules template
        
        Args:
            prompt: Original prompt used for generation
            llm_response: response from LLM in JSON format
            
        Returns:
            VerificationResult with validation results
        """
        try:
            # Read validation rules template
            if not validation_rules_path:
                return VerificationResult(
                    is_valid=False,
                    error_message="Validation rules path not specified in config"
                )
                
            with open(validation_rules_path, 'r', encoding='utf-8') as f:
                validation_template = f.read()
            
            # Prepare validation prompt
            validation_prompt = validation_template.format(
                task=prompt,
                llm_response=json5.dumps(llm_response)
            )
            
            # Send validation request
            validation_result = await self._send_request(validation_prompt, "validation")
            
            if not validation_result[0].get('success', False):
                return VerificationResult(
                    is_valid=False,
                    error_message=f"Validation request failed: {validation_result[0].get('error', 'Unknown error')}",
                )
            
            # Parse validation response
            try:
                validation_content = validation_result[0].get('choices', [{}])[0].get('message', {}).get('content', '')
                validation_data = json5.loads(validation_content)
                
                return VerificationResult(
                    is_valid=validation_data.get('is_valid', False),
                    parsed_response=validation_data.get('parsed_response')
                )
            except json5.JSONDecodeError as e:
                return VerificationResult(
                    is_valid=False,
                    error_message=f"Failed to parse validation response: {str(e)}",
                    raw_response=validation_content
                )
                
        except Exception as e:
            return VerificationResult(
                is_valid=False,
                error_message=f"Validation failed: {str(e)}",
            )
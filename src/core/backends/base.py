from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Type
import json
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
    parsed_response: Optional[Dict] = None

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

    def verify_response(self, response: Dict) -> VerificationResult:
        """Verify model response format and content"""
        try:
            logging.info(f"Starting verification of response: {json.dumps(response, indent=2)}")
            
            # Check if response has error
            if "error" in response:
                logging.error(f"Response contains error: {response['error']}")
                return VerificationResult(
                    is_valid=False,
                    error_message=response["error"],
                    raw_response=str(response)
                )

            # If response already contains parsed JSON
            if "parsed" in response:
                logging.info(f"Response already contains parsed JSON: {json.dumps(response['parsed'], indent=2)}")
                return VerificationResult(
                    is_valid=True,
                    parsed_response=response["parsed"],
                    raw_response=response["content"]
                )

            # Extract content from response
            content = response.get("content")
            if not content:
                logging.error("No content found in response")
                return VerificationResult(
                    is_valid=False,
                    error_message="No content found in response",
                    raw_response=str(response)
                )

            logging.info(f"Extracted content: {content}")

            # Try to parse JSON from content
            try:
                # Find JSON-like structure in the content
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if not json_match:
                    logging.error(f"No JSON structure found in content: {content}")
                    return VerificationResult(
                        is_valid=False,
                        error_message="No JSON structure found in response",
                        raw_response=content
                    )

                json_str = json_match.group()
                logging.info(f"Found JSON string: {json_str}")
                
                parsed = json.loads(json_str)
                logging.info(f"Successfully parsed JSON: {json.dumps(parsed, indent=2)}")

                # Verify that parsed response is a dictionary
                if not isinstance(parsed, dict):
                    logging.error(f"Parsed response is not a dictionary: {type(parsed)}")
                    return VerificationResult(
                        is_valid=False,
                        error_message="Parsed response is not a dictionary",
                        raw_response=content,
                        parsed_response=parsed
                    )

                logging.info("Verification successful")
                return VerificationResult(
                    is_valid=True,
                    parsed_response=parsed,
                    raw_response=content
                )

            except json.JSONDecodeError as e:
                logging.error(f"JSON decode error: {str(e)}")
                return VerificationResult(
                    is_valid=False,
                    error_message=f"Failed to parse JSON: {str(e)}",
                    raw_response=content
                )

        except Exception as e:
            logging.error(f"Verification failed with exception: {str(e)}")
            return VerificationResult(
                is_valid=False,
                error_message=f"Verification failed: {str(e)}",
                raw_response=str(response)
            )

    def verify_parsed_response(self, parsed: Dict) -> VerificationResult:
        """Verify parsed response structure. Override in subclasses if needed."""
        return VerificationResult(is_valid=True, parsed_response=parsed)

    async def generate_with_verification(self, prompts: List[str]) -> List[Dict]:
        """Generate responses and verify them"""
        results = await self.generate(prompts)
        verified_results = []

        for i, result in enumerate(results):
            logging.info(f"Processing result {i}: {json.dumps(result, indent=2)}")
            verification = self.verify_response(result)
            logging.info(f"Verification result: {verification}")
            if verification.is_valid:
                verified_results.append(verification.parsed_response)
            else:
                logging.error(f"Verification failed for result {i}: {verification.error_message}")
                verified_results.append({
                    "error": verification.error_message,
                    "raw_response": verification.raw_response
                })

        return verified_results
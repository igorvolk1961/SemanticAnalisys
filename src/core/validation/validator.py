from typing import Dict, List, Optional, Tuple, Set
import json5
from pathlib import Path
from loguru import logger
from pydantic import BaseModel, Field
from enum import Enum
import re

class ErrorSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

class ErrorType(BaseModel):
    code: str
    error_type: str
    severity: ErrorSeverity
    exception: Optional[str] = None

    def check_exception(self, error_context: Dict) -> bool:
        """Check if the error falls under any exception"""
        if not self.exception:
            return False
            
        # Parse exception rules
        exception_rules = self.exception.split("НЕ считается ошибкой")
        if len(exception_rules) > 1:
            exception_conditions = exception_rules[1].strip().split("\\")
            for condition in exception_conditions:
                condition = condition.strip()
                if not condition:
                    continue
                    
                # Check each exception condition
                if condition.startswith("пропуск:"):
                    # Handle skip conditions
                    skip_items = [item.strip() for item in condition[8:].split("-")]
                    if any(item in error_context.get("text", "") for item in skip_items):
                        return True
                elif condition.startswith("в случае"):
                    # Handle case conditions
                    case_condition = condition[8:].strip()
                    if case_condition in error_context.get("context", ""):
                        return True
                        
        return False

class ValidationError(BaseModel):
    error: str
    severity: ErrorSeverity
    context: Optional[Dict] = None

class ErrorTypeGroup(BaseModel):
    code: str
    errors: List[ValidationError]

class ValidationResult(BaseModel):
    errors_types: List[ErrorTypeGroup]
    severity_summary: Dict[ErrorSeverity, int]
    ignored_errors: List[Dict] = Field(default_factory=list)

class SeverityWeights(BaseModel):
    critical: int = Field(4, ge=1)
    high: int = Field(3, ge=1)
    medium: int = Field(2, ge=1)
    low: int = Field(1, ge=1)

class Validator:
    def __init__(self, 
                 validation_prompt_path: Path,
                 correction_prompt_path: Path,
                 max_retries: int = 3,
                 severity_weights: Optional[Dict[str, int]] = None):
        self.validation_prompt_path = validation_prompt_path
        self.correction_prompt_path = correction_prompt_path
        self.max_retries = max_retries
        self.severity_weights = SeverityWeights(**(severity_weights or {}))
        self._load_prompts()
        self._load_error_types()
        self._setup_logging()

    def _setup_logging(self):
        """Setup detailed logging for validation process"""
        logger.add(
            "logs/validation.log",
            rotation="1 day",
            retention="7 days",
            level="DEBUG",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"
        )

    def _load_prompts(self):
        """Load validation prompts from files"""
        with open(self.validation_prompt_path, 'r', encoding='utf-8') as f:
            self.validation_prompt = json5.loads(f.read())
            
        with open(self.correction_prompt_path, 'r', encoding='utf-8') as f:
            self.correction_prompt = f.read()

    def _load_error_types(self):
        """Load error types and their severity levels"""
        self.error_types = {
            error_type["code"]: ErrorType(**error_type)
            for error_type in self.validation_prompt["error_types"]
        }
        logger.debug(f"Loaded {len(self.error_types)} error types")

    def _format_validation_prompt(self, 
                                task_description: str,
                                schema: Dict,
                                input_text: str,
                                response: Dict) -> str:
        """Format validation prompt with context"""
        return self.validation_prompt["user"].format(
            task_description=task_description,
            schema=json.dumps(schema, indent=2),
            input=input_text,
            response=json.dumps(response, indent=2)
        )

    def _format_correction_prompt(self, 
                                validation_result: ValidationResult,
                                current_response: Dict) -> str:
        """Format prompt for requesting corrections"""
        error_descriptions = []
        for error_group in validation_result.errors_types:
            for error in error_group.errors:
                error_descriptions.append(
                    f"- {error_group.code} ({error.severity}): {error.error}"
                )
        
        error_text = "\n".join(error_descriptions)
        
        return self.correction_prompt.format(
            validation_errors=error_text,
            current_response=json.dumps(current_response, indent=2)
        )

    def _calculate_error_score(self, validation_result: ValidationResult) -> int:
        """Calculate total error score based on severity weights"""
        score = 0
        for error_group in validation_result.errors_types:
            for error in error_group.errors:
                weight = getattr(self.severity_weights, error.severity.value)
                score += weight
        return score

    def _is_better_result(self, 
                         current: ValidationResult,
                         best: Optional[ValidationResult]) -> bool:
        """Compare validation results to find the best one"""
        if best is None:
            return True
        
        current_score = self._calculate_error_score(current)
        best_score = self._calculate_error_score(best)
        
        if current_score != best_score:
            return current_score < best_score
            
        # If scores are equal, compare by severity levels
        for severity in [ErrorSeverity.CRITICAL, ErrorSeverity.HIGH, 
                        ErrorSeverity.MEDIUM, ErrorSeverity.LOW]:
            current_count = current.severity_summary.get(severity, 0)
            best_count = best.severity_summary.get(severity, 0)
            if current_count != best_count:
                return current_count < best_count
                
        return False

    def _check_exceptions(self, 
                         error_type: ErrorType,
                         error: ValidationError,
                         response: Dict) -> bool:
        """Check if error falls under any exception"""
        error_context = {
            "text": error.error,
            "context": json.dumps(response),
            "severity": error.severity.value
        }
        return error_type.check_exception(error_context)

    async def validate_response(self,
                              backend,
                              task_description: str,
                              schema: Dict,
                              input_text: str,
                              response: Dict) -> Tuple[Dict, ValidationResult]:
        """
        Validate LLM response and return the best result after retries
        
        Args:
            backend: LLM backend instance
            task_description: Description of the task
            schema: Expected response schema
            input_text: Input text that was processed
            response: LLM response to validate
            
        Returns:
            Tuple of (best_response, validation_result)
        """
        best_result = None
        best_response = response
        attempts = 0

        while attempts < self.max_retries:
            logger.info(f"Starting validation attempt {attempts + 1}/{self.max_retries}")
            
            # Format and send validation prompt
            validation_prompt = self._format_validation_prompt(
                task_description, schema, input_text, response
            )
            
            # Get validation result
            validation_response = await backend.generate([validation_prompt])
            if not validation_response or not validation_response[0].get("success"):
                logger.error(f"Validation attempt {attempts + 1} failed")
                attempts += 1
                continue

            try:
                # Parse validation result
                validation_result = ValidationResult(**validation_response[0])
                
                # Check for exceptions and filter out ignored errors
                filtered_errors = []
                ignored_errors = []
                
                for error_group in validation_result.errors_types:
                    filtered_group = ErrorTypeGroup(code=error_group.code, errors=[])
                    for error in error_group.errors:
                        error_type = self.error_types.get(error_group.code)
                        if error_type and self._check_exceptions(error_type, error, response):
                            ignored_errors.append({
                                "code": error_group.code,
                                "error": error.error,
                                "severity": error.severity.value,
                                "reason": "Exception rule matched"
                            })
                        else:
                            filtered_group.errors.append(error)
                    
                    if filtered_group.errors:
                        filtered_errors.append(filtered_group)
                
                validation_result.errors_types = filtered_errors
                validation_result.ignored_errors = ignored_errors
                
                # Log validation results
                self._log_validation_result(validation_result, attempts + 1)
                
                # If no errors found, return the response
                if not validation_result.errors_types:
                    logger.info("Validation successful - no errors found")
                    return response, validation_result
                
                # If this is the best result so far, update best
                if self._is_better_result(validation_result, best_result):
                    logger.info("New best result found")
                    best_result = validation_result
                    best_response = response

                # If we have errors, try to fix them
                if validation_result.errors_types:
                    # Format and send correction prompt
                    correction_prompt = self._format_correction_prompt(
                        validation_result,
                        response
                    )
                    
                    # Get corrected response
                    correction_response = await backend.generate([correction_prompt])
                    if correction_response and correction_response[0].get("success"):
                        try:
                            corrected = json.loads(correction_response[0]["content"])
                            response = corrected
                            logger.info("Successfully applied corrections")
                        except json.JSONDecodeError:
                            logger.error("Failed to parse corrected response")
                    
            except Exception as e:
                logger.error(f"Error processing validation result: {e}")
            
            attempts += 1

        # Log final result
        if best_result:
            logger.info("Validation completed with best result:")
            self._log_validation_result(best_result, attempts, is_final=True)
        else:
            logger.warning("Validation completed without finding a valid result")

        return best_response, best_result

    def _log_validation_result(self, 
                             result: ValidationResult,
                             attempt: int,
                             is_final: bool = False):
        """Log detailed validation results"""
        prefix = "Final" if is_final else f"Attempt {attempt}"
        
        logger.info(f"{prefix} validation results:")
        logger.info(f"Total errors: {sum(result.severity_summary.values())}")
        
        for severity in ErrorSeverity:
            count = result.severity_summary.get(severity, 0)
            if count > 0:
                logger.info(f"- {severity.value}: {count}")
        
        if result.ignored_errors:
            logger.info(f"Ignored errors: {len(result.ignored_errors)}")
            for error in result.ignored_errors:
                logger.debug(f"  - {error['code']}: {error['error']} ({error['reason']})")
        
        for error_group in result.errors_types:
            logger.info(f"Error group {error_group.code}:")
            for error in error_group.errors:
                logger.info(f"  - {error.severity.value}: {error.error}") 
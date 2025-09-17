"""
Этап LLM валидации эллипсисов (тире)
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from fragment_models.fragment_processing_stages import (
    FragmentProcessingState, 
    FragmentProcessingStage,
    EllipsisResult
)
from .fragment_base import BaseFragmentStage
from services.dash_validation_service import DashValidationService
from backends.base_backend import BaseBackend


class FragmentLLMEllipsisValidationStage(BaseFragmentStage):
    """Этап LLM валидации эллипсисов (тире)"""
    
    def __init__(self, llm_backend: BaseBackend, model_type: str = "medium"):
        super().__init__(FragmentProcessingStage.LLM_ELLIPSIS)
        self.dash_validation_service = DashValidationService(llm_backend, model_type)
    
    async def process(self, state: FragmentProcessingState) -> FragmentProcessingState:
        """Валидация эллипсисов с помощью LLM"""
        self._log_stage_start(state)
        
        # Проверяем, нужно ли пропустить этот этап
        if "llm_ellipsis" in state.stages_to_skip:
            state.current_stage = self.stage_name
            return state
        
        # Импортируем EllipsisResult в начале метода
        from fragment_models.fragment_processing_stages import EllipsisResult
        
        try:
            # Проверяем кэш
            cache_key = f"{self.stage_name.value}:{state.document_id}:{state.global_fragment_number}"
            logger.info(f"🔍 Проверяем кэш для ключа: {cache_key}")
            logger.info(f"🔍 force_restart: {state.force_restart}")
            cached_result = self._load_from_cache(state, cache_key)
            logger.info(f"🔍 Результат загрузки из кэша: {cached_result is not None}")
            if cached_result:
                state.simple_ellipsis = EllipsisResult(**cached_result)
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state
            
            # Проверяем, есть ли эллипсисы для валидации
            if not state.simple_ellipsis or not state.simple_ellipsis.ellipsis_markers:
                logger.info("Нет эллипсисов для LLM валидации")
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state
            
            # Получаем маркеры эллипсисов
            ellipsis_markers = state.simple_ellipsis.ellipsis_markers
            
            # Фильтруем только маркеры, которые требуют LLM валидации
            llm_markers = [marker for marker in ellipsis_markers 
                          if marker.get('needs_llm_resolution', False)]
            
            # Логируем информацию о фильтрации
            total_markers = len(ellipsis_markers)
            logger.info(f"Всего маркеров эллипсисов: {total_markers}")
            logger.info(f"Маркеров, требующих LLM валидации: {len(llm_markers)}")
            
            if not llm_markers:
                logger.info("Нет маркеров, требующих LLM валидации")
                state.current_stage = self.stage_name
                self._log_stage_end(state)
                return state
            
            logger.info(f"Валидируем {len(llm_markers)} маркеров с помощью LLM")
            
            # Подготавливаем данные для валидации
            dash_replacements = []
            for marker in llm_markers:
                dash_replacements.append({
                    'text': marker.get('text', ''),
                    'replacement': marker.get('replacement', ''),
                    'dash_position': marker.get('dash_position', 0),
                    'type': marker.get('type', ''),
                    'description': marker.get('description', ''),
                    'token_indices': marker.get('token_indices', [])
                })
            
            # Добавляем токены к каждому маркеру для создания контекста
            tokens = state.linguistic_analysis.tokens if hasattr(state.linguistic_analysis, 'tokens') else []
            for replacement in dash_replacements:
                replacement['tokens'] = tokens
            
            # Валидируем с помощью LLM
            validated_replacements = await self.dash_validation_service.validate_dash_replacements(
                state.content, dash_replacements
            )
            
            logger.info(f"LLM валидация вернула {len(validated_replacements)} результатов")
            for i, result in enumerate(validated_replacements):
                logger.info(f"Результат {i+1}: {result}")
            
            # Обновляем маркеры на основе валидации
            updated_markers = self._update_markers_with_validation(
                ellipsis_markers, validated_replacements
            )
            
            # Пересчитываем статистику
            resolved_count = sum(1 for marker in updated_markers if marker.get('replacement') is not None)
            unresolved_count = len(updated_markers) - resolved_count
            
            # Создаем обновленный результат
            updated_result = EllipsisResult(
                resolved_text=state.content,
                ellipsis_markers=updated_markers,
                method="llm_validation",
                needs_llm_resolution=False  # После LLM валидации больше не требуется
            )
            
            # Обновляем состояние
            state.simple_ellipsis = updated_result
            state.current_stage = self.stage_name
            
            # Сохраняем результат в кэш
            cache_key = f"{self.stage_name.value}:{state.document_id}:{state.global_fragment_number}"
            self._save_to_cache(state, cache_key, updated_result)
            
            logger.info(f"LLM валидация завершена. Разрешено: {resolved_count}, неразрешено: {unresolved_count}")
            
        except Exception as e:
            logger.error(f"Ошибка LLM валидации эллипсисов: {e}")
            # В случае ошибки оставляем исходные маркеры и добавляем ошибку в состояние
            if not hasattr(state, 'errors'):
                state.errors = []
            state.errors.append(f"LLM валидация эллипсисов: {e}")
            pass
        
        self._log_stage_end(state)
        return state
    
    def _update_markers_with_validation(self, ellipsis_markers: List[Dict], 
                                      validated_replacements: List[Dict]) -> List[Dict]:
        """
        Обновляет маркеры на основе результатов LLM валидации
        
        Args:
            ellipsis_markers: Исходные маркеры эллипсисов
            validated_replacements: Результаты LLM валидации
            
        Returns:
            Обновленные маркеры эллипсисов
        """
        updated_markers = []
        llm_updated_count = 0
        
        for marker in ellipsis_markers:
            if marker.get('needs_llm_resolution', False):
                # Находим соответствующую валидацию
                validation = self._find_validation_for_marker(marker, validated_replacements)
                
                if validation:
                    # Обновляем маркер на основе валидации
                    updated_marker = self._apply_validation_to_marker(marker, validation)
                    updated_markers.append(updated_marker)
                    llm_updated_count += 1
                else:
                    # Валидация не найдена, оставляем как есть
                    updated_markers.append(marker)
            else:
                # Маркер не требует LLM валидации - просто копируем без изменений
                updated_markers.append(marker)
        
        logger.info(f"Обновлено {llm_updated_count} маркеров после LLM валидации (из {len(validated_replacements)} обработанных)")
        return updated_markers
    
    def _find_validation_for_marker(self, marker: Dict, validated_replacements: List[Dict]) -> Optional[Dict]:
        """Находит валидацию для конкретного маркера"""
        for validated in validated_replacements:
            if (validated.get('text') == marker.get('text') and 
                validated.get('replacement') == marker.get('replacement')):
                return validated.get('validation')
        return None
    
    def _apply_validation_to_marker(self, marker: Dict, validation: Dict) -> Dict:
        """
        Применяет результаты валидации к маркеру
        
        Args:
            marker: Исходный маркер
            validation: Результат валидации
            
        Returns:
            Обновленный маркер
        """
        updated_marker = marker.copy()
        
        # Убираем поле description, так как оно относится к исходной, возможно неправильной замене
        if 'description' in updated_marker:
            del updated_marker['description']
        
        # Убираем атрибут needs_llm_resolution - он не нужен
        if 'needs_llm_resolution' in updated_marker:
            del updated_marker['needs_llm_resolution']
        
        if validation.get('replacement_correct', True):
            # Замена корректна, оставляем как есть
            updated_marker['validation_reasoning'] = validation.get('reasoning', '')
        else:
            # Замена некорректна, обновляем или удаляем
            correct_replacement = validation.get('correct_replacement')
            if correct_replacement:
                updated_marker['replacement'] = correct_replacement
                updated_marker['validation_reasoning'] = validation.get('reasoning', '')
            else:
                # Замена была отменена - убираем token_indices и dash_position, меняем type на dash_function
                if 'token_indices' in updated_marker:
                    del updated_marker['token_indices']
                if 'dash_position' in updated_marker:
                    del updated_marker['dash_position']
                
                # Меняем type на значение dash_function из результата LLM
                dash_function = validation.get('dash_function', 'dash_cancelled')
                updated_marker['type'] = dash_function
                
                updated_marker['replacement'] = None
                updated_marker['validation_reasoning'] = validation.get('reasoning', '')
        
        return updated_marker

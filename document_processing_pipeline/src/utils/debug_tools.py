"""
Утилиты для отладки и управления кэшем
"""

import sys
from pathlib import Path
from loguru import logger
import json
from typing import Dict, Any, Optional, List

# Добавляем путь к модулям
sys.path.append(str(Path(__file__).parent.parent))

from cache.manager import cache_manager
from config import ConfigManager


class DebugTools:
    """Утилиты для отладки и управления кэшем"""
    
    @staticmethod
    def clear_cache(stage: Optional[str] = None, document_id: Optional[str] = None):
        """Очистка кэша"""
        if stage:
            logger.info(f"Очистка кэша для этапа: {stage}")
            # TODO: Реализовать очистку по этапу
        elif document_id:
            logger.info(f"Очистка кэша для документа: {document_id}")
            # TODO: Реализовать очистку по документу
        else:
            logger.info("Очистка всего кэша")
            cache_manager.clear()
    
    @staticmethod
    def show_cache_status():
        """Показать статус кэша"""
        logger.info("=== СТАТУС КЭША ===")
        logger.info(f"Кэш работает: {cache_manager.is_working()}")
        logger.info(f"Тип кэша: {type(cache_manager).__name__}")
        
        # Показать статистику persistent кэша
        if hasattr(cache_manager, '_cache'):
            cache_size = len(cache_manager._cache)
            logger.info(f"Размер кэша: {cache_size} записей")
            
            # Показать этапы в кэше
            stages = set()
            for key in cache_manager._cache.keys():
                if ':' in key:
                    stage = key.split(':')[1]
                    stages.add(stage)
            
            logger.info(f"Этапы в кэше: {', '.join(sorted(stages))}")
    
    @staticmethod
    def show_document_cache(document_text: str):
        """Показать кэш для конкретного документа"""
        logger.info("=== КЭШ ДОКУМЕНТА ===")
        
        stages = ["structure_extraction", "topic_fragmentation", "structure_enrichment"]
        
        for stage in stages:
            cached_data = cache_manager.get(document_text, stage)
            if cached_data:
                logger.info(f"✅ {stage}: найдено")
                if isinstance(cached_data, dict):
                    logger.info(f"   Тип: {type(cached_data).__name__}")
                    if stage == "structure_enrichment":
                        logger.info(f"   Фрагментов: {cached_data.get('processed_fragments', 'N/A')}")
                    elif stage == "structure_extraction":
                        logger.info(f"   Секций: {cached_data.get('sections_count', 'N/A')}")
            else:
                logger.info(f"❌ {stage}: не найдено")
    
    @staticmethod
    def force_restart_from_stage(stage: str):
        """Принудительный перезапуск с определенного этапа"""
        config_manager = ConfigManager()
        config = config_manager.get_config()
        config["debug"]["force_restart_from_stage"] = stage
        
        # Сохраняем конфигурацию
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        import yaml
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Установлен принудительный перезапуск с этапа: {stage}")
    
    @staticmethod
    def force_restart_fragments():
        """Принудительный перезапуск обработки фрагментов"""
        config_manager = ConfigManager()
        config = config_manager.get_config()
        config["debug"]["force_restart_fragments"] = True
        
        # Сохраняем конфигурацию
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        import yaml
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info("Установлен принудительный перезапуск обработки фрагментов")
    
    @staticmethod
    def reset_debug_settings():
        """Сброс настроек отладки"""
        config_manager = ConfigManager()
        config = config_manager.get_config()
        config["debug"]["force_restart_from_stage"] = None
        config["debug"]["force_restart_fragments"] = False
        config["debug"]["skip_fragment_cache"] = False
        
        # Сохраняем конфигурацию
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        import yaml
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info("Настройки отладки сброшены")
    
    @staticmethod
    def set_debug_fragment(section_number: Optional[int] = None, subsection_number: Optional[int] = None, 
                          subsubsection_number: Optional[int] = None, fragment_number: Optional[int] = None):
        """Установить отладку конкретного фрагмента"""
        config_manager = ConfigManager()
        config = config_manager.get_config()
        config["debug"]["debug_fragment"]["enabled"] = True
        config["debug"]["debug_fragment"]["section_number"] = section_number
        config["debug"]["debug_fragment"]["subsection_number"] = subsection_number
        config["debug"]["debug_fragment"]["subsubsection_number"] = subsubsection_number
        config["debug"]["debug_fragment"]["fragment_number"] = fragment_number
        
        # Сохраняем конфигурацию
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        import yaml
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"Установлена отладка фрагмента: секция={section_number}, подсекция={subsection_number}, подподсекция={subsubsection_number}, фрагмент={fragment_number}")
    
    @staticmethod
    def show_debug_settings():
        """Показать текущие настройки отладки"""
        config_manager = ConfigManager()
        config = config_manager.get_config()
        debug_config = config.get("debug", {})
        debug_fragment_config = debug_config.get("debug_fragment", {})
        
        logger.info("=== НАСТРОЙКИ ОТЛАДКИ ===")
        logger.info(f"Принудительный перезапуск с этапа: {debug_config.get('force_restart_from_stage', 'None')}")
        logger.info(f"Принудительный перезапуск фрагментов: {debug_config.get('force_restart_fragments', False)}")
        logger.info(f"Пропуск кэша фрагментов: {debug_config.get('skip_fragment_cache', False)}")
        logger.info(f"Подробное логирование: {debug_config.get('verbose_logging', True)}")
        
        logger.info("=== ОТЛАДКА ФРАГМЕНТА ===")
        logger.info(f"Включена: {debug_fragment_config.get('enabled', False)}")
        if debug_fragment_config.get('enabled', False):
            logger.info(f"Секция: {debug_fragment_config.get('section_number', 'любая')}")
            logger.info(f"Подсекция: {debug_fragment_config.get('subsection_number', 'любая')}")
            logger.info(f"Подподсекция: {debug_fragment_config.get('subsubsection_number', 'любая')}")
            logger.info(f"Фрагмент: {debug_fragment_config.get('fragment_number', 'любой')}")


    @staticmethod
    def disable_debug_fragment():
        """Отключить отладку конкретного фрагмента"""
        config_manager = ConfigManager()
        config = config_manager.get_config()
        config["debug"]["debug_fragment"]["enabled"] = False
        config["debug"]["debug_fragment"]["section_number"] = None
        config["debug"]["debug_fragment"]["subsection_number"] = None
        config["debug"]["debug_fragment"]["subsubsection_number"] = None
        config["debug"]["debug_fragment"]["fragment_number"] = None
        
        # Сохраняем конфигурацию
        config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        import yaml
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info("Отладка конкретного фрагмента отключена")


def main():
    """Интерактивная утилита для управления кэшем"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Утилита для отладки и управления кэшем")
    parser.add_argument("--status", action="store_true", help="Показать статус кэша")
    parser.add_argument("--clear", action="store_true", help="Очистить весь кэш")
    parser.add_argument("--restart-stage", type=str, help="Принудительный перезапуск с этапа")
    parser.add_argument("--restart-fragments", action="store_true", help="Принудительный перезапуск фрагментов")
    parser.add_argument("--reset-debug", action="store_true", help="Сброс настроек отладки")
    parser.add_argument("--show-debug", action="store_true", help="Показать настройки отладки")
    parser.add_argument("--debug-fragment", nargs='*', help="Отладка конкретного фрагмента (секция подсекция подподсекция фрагмент)")
    parser.add_argument("--disable-debug-fragment", action="store_true", help="Отключить отладку фрагмента")
    
    args = parser.parse_args()
    
    if args.status:
        DebugTools.show_cache_status()
    elif args.clear:
        DebugTools.clear_cache()
    elif args.restart_stage:
        DebugTools.force_restart_from_stage(args.restart_stage)
    elif args.restart_fragments:
        DebugTools.force_restart_fragments()
    elif args.reset_debug:
        DebugTools.reset_debug_settings()
    elif args.show_debug:
        DebugTools.show_debug_settings()
    elif args.debug_fragment:
        # Парсим аргументы для отладки фрагмента
        section = int(args.debug_fragment[0]) if len(args.debug_fragment) > 0 and args.debug_fragment[0] != 'null' else None
        subsection = int(args.debug_fragment[1]) if len(args.debug_fragment) > 1 and args.debug_fragment[1] != 'null' else None
        subsubsection = int(args.debug_fragment[2]) if len(args.debug_fragment) > 2 and args.debug_fragment[2] != 'null' else None
        fragment = int(args.debug_fragment[3]) if len(args.debug_fragment) > 3 and args.debug_fragment[3] != 'null' else None
        DebugTools.set_debug_fragment(section, subsection, subsubsection, fragment)
    elif args.disable_debug_fragment:
        DebugTools.disable_debug_fragment()
    else:
        # Интерактивный режим
        print("=== УТИЛИТА ОТЛАДКИ КЭША ===")
        print("1. Показать статус кэша")
        print("2. Очистить кэш")
        print("3. Принудительный перезапуск с этапа")
        print("4. Принудительный перезапуск фрагментов")
        print("5. Сброс настроек отладки")
        print("6. Показать настройки отладки")
        print("7. Отладка конкретного фрагмента")
        print("8. Отключить отладку фрагмента")
        print("0. Выход")
        
        choice = input("Выберите действие: ")
        
        if choice == "1":
            DebugTools.show_cache_status()
        elif choice == "2":
            DebugTools.clear_cache()
        elif choice == "3":
            stage = input("Введите название этапа: ")
            DebugTools.force_restart_from_stage(stage)
        elif choice == "4":
            DebugTools.force_restart_fragments()
        elif choice == "5":
            DebugTools.reset_debug_settings()
        elif choice == "6":
            DebugTools.show_debug_settings()
        elif choice == "7":
            section = input("Номер секции (или Enter для пропуска): ")
            subsection = input("Номер подсекции (или Enter для пропуска): ")
            subsubsection = input("Номер подподсекции (или Enter для пропуска): ")
            fragment = input("Номер фрагмента (или Enter для пропуска): ")
            
            section = int(section) if section.strip() else None
            subsection = int(subsection) if subsection.strip() else None
            subsubsection = int(subsubsection) if subsubsection.strip() else None
            fragment = int(fragment) if fragment.strip() else None
            
            DebugTools.set_debug_fragment(section, subsection, subsubsection, fragment)
        elif choice == "8":
            DebugTools.disable_debug_fragment()
        elif choice == "0":
            print("Выход")
        else:
            print("Неверный выбор")


if __name__ == "__main__":
    main()

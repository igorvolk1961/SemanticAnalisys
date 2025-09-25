"""
Патч для pymorphy2 для совместимости с Python 3.12+
"""

import inspect
import sys
import pymorphy2.units.base

def apply_pymorphy_patch():
    """
    Применяет патч для pymorphy2, заменяя inspect.getargspec на inspect.getfullargspec
    """
    if sys.version_info >= (3, 11):
        # Патчим inspect.getargspec для совместимости с Python 3.11+
        if not hasattr(inspect, 'getargspec'):
            def patched_getargspec(func):
                """Замена для inspect.getargspec, которая удалена в Python 3.11+"""
                sig = inspect.signature(func)
                args = []
                varargs = None
                varkw = None
                defaults = []
                
                for param_name, param in sig.parameters.items():
                    if param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                        args.append(param_name)
                        if param.default != inspect.Parameter.empty:
                            defaults.append(param.default)
                    elif param.kind == inspect.Parameter.VAR_POSITIONAL:
                        varargs = param_name
                    elif param.kind == inspect.Parameter.VAR_KEYWORD:
                        varkw = param_name
                
                return inspect.ArgSpec(args, varargs, varkw, tuple(defaults) if defaults else None)
            
            inspect.getargspec = patched_getargspec

# Добавляем ArgSpec если его нет (для Python 3.12+)
if not hasattr(inspect, 'ArgSpec'):
    class ArgSpec:
        def __init__(self, args, varargs, keywords, defaults):
            self.args = args
            self.varargs = varargs
            self.keywords = keywords
            self.defaults = defaults
        
        def __iter__(self):
            return iter((self.args, self.varargs, self.keywords, self.defaults))
    
    inspect.ArgSpec = ArgSpec 

# Применяем патч
apply_pymorphy_patch() 
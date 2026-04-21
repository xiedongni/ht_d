import importlib
import inspect

def call_by_config(func, config: dict):
    sig = inspect.signature(func)
    params = sig.parameters
    
    # 如果函数有 **kwargs 参数，可以直接传入所有配置
    has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD 
                    for p in params.values())
    
    if has_kwargs:
        return func(**config)
    
    # 否则过滤参数
    filtered_args = {k: v for k, v in config.items() if k in params}
    return func(**filtered_args)

def get_attr(module_name, attr_name):
    module_obj = importlib.import_module(module_name)
    attr = getattr(module_obj, attr_name)
    return attr

class Lib:
    def __init__(self, module_name: str, config: dict = None):
        self.module_name = module_name
        self.config = config or {}

    def get_attr(self, attr_name: str, **kwargs):
        config_copy = self.config.copy()
        config_copy.update(kwargs)
        return AnyModule({"module": self.module_name, "name": attr_name}, **config_copy)

class AnyModule:
    def __init__(self, config: dict, **kwargs):
        """
        初始化 AnyModule
        
        Args:
            config: 配置字典，必须包含 'module' 和 'name' 键
            **kwargs: 运行时覆盖参数，会合并到config中
        """
        # 使用 __dict__ 直接设置属性，避免触发 __setattr__
        self.__dict__['config'] = config.copy()
        
        # 验证必要配置
        if 'module' not in self.config:
            raise ValueError("config must contain 'module' key")
        if 'name' not in self.config and 'class' in self.config:
            self.config['name'] = self.config.pop('class')
        if 'name' not in self.config:
            raise ValueError("config must contain 'name' key")
        
        # 合并kwargs到config
        self.config.update(kwargs)
        
        # 导入模块并获取属性
        module_name = self.config.pop('module')
        attr_name = self.config.pop('name')
        
        try:
            module = importlib.import_module(module_name)
            self.__dict__['target'] = getattr(module, attr_name)
        except ImportError as e:
            raise ImportError(f"Failed to import module '{module_name}': {e}")
        except AttributeError as e:
            raise AttributeError(f"Module '{module_name}' has no attribute '{attr_name}': {e}")
        
        # 预先判断是否是类
        self.__dict__['_is_class'] = inspect.isclass(self.target)
        self.__dict__['_instance'] = None  # 缓存的实例
    
    def __call__(self, *args, **kwargs):
        """
        调用目标对象（类或函数）
        
        Args:
            *args: 位置参数
            **kwargs: 关键字参数，会覆盖config中的同名参数
        """
        # 合并参数：config参数 < 调用时kwargs
        all_params = self.config.copy()
        all_params.update(kwargs)
        
        # 获取目标对象的签名
        try:
            if self._is_class:
                sig = inspect.signature(self.target.__init__)
            else:
                sig = inspect.signature(self.target)
        except (ValueError, TypeError):
            # 如果无法获取签名（如C扩展），直接调用
            return self.target(*args, **all_params)
        
        # 过滤参数：只保留目标对象接受的参数
        params = sig.parameters
        has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD 
                        for p in params.values())
        
        if has_kwargs:
            # 有**kwargs，传入所有参数
            filtered_params = all_params
        else:
            # 过滤参数
            if self._is_class:
                # 对于类，排除self参数
                filtered_params = {k: v for k, v in all_params.items() 
                                 if k in params and k != 'self'}
            else:
                filtered_params = {k: v for k, v in all_params.items() 
                                 if k in params}
        
        # 调用目标对象
        try:
            if self._is_class:
                instance = self.target(*args, **filtered_params)
                self.__dict__['_instance'] = instance
                return instance
            else:
                return self.target(*args, **filtered_params)
        except Exception as e:
            raise RuntimeError(f"Failed to call '{self.target.__name__}': {e}")
    
    def __getattr__(self, name):
        """
        动态获取属性，将属性访问转发给目标对象
        
        Args:
            name: 属性名
        """
        # 检查是否是内部属性
        if name in ['config', 'target', '_is_class', '_instance']:
            # 这些是内部属性，应该由 __getattribute__ 处理
            # 如果到达这里，说明属性不存在
            raise AttributeError(f"'AnyModule' object has no attribute '{name}'")
        
        # 如果是类，创建实例并获取属性
        if self._is_class:
            # 检查是否有缓存的实例
            if self._instance is None:
                self._instance = self.__call__()
            
            # 从实例获取属性
            return getattr(self._instance, name)
        else:
            raise AttributeError(f"'{type(self.target).__name__}' is not a class, has no attribute '{name}'")
    
    def __setattr__(self, name, value):
        """
        设置属性，直接操作 __dict__ 避免递归
        """
        self.__dict__[name] = value
    
    def __getattribute__(self, name):
        """
        获取属性，处理内部属性的访问
        """
        # 内部属性直接通过 __dict__ 获取
        if name in ['config', 'target', '_is_class', '_instance']:
            try:
                return self.__dict__[name]
            except KeyError:
                raise AttributeError(f"'AnyModule' object has no attribute '{name}'")
        
        # 其他属性使用默认的 __getattribute__
        return object.__getattribute__(self, name)

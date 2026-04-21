import multiprocessing
from multiprocessing import Manager, Pool
from typing import Any, Union

class SharedVar:
    """共享变量描述符"""
    
    def __init__(self, default: Any = 0):
        self.default = default
        self.var_name = None
    
    def __set_name__(self, owner, name):
        self.var_name = name
        self.storage_name = f"_shared_{name}"
    
    def __get__(self, obj, objtype=None) -> Any:
        if obj is None:
            return self
        
        if not hasattr(obj, self.storage_name):
            # 延迟初始化
            self._init_shared_var(obj)
        
        shared_obj = getattr(obj, self.storage_name)
        
        # 返回适当的值
        if hasattr(shared_obj, 'value'):
            return shared_obj.value
        elif isinstance(shared_obj, dict):
            return dict(shared_obj)
        elif isinstance(shared_obj, list):
            return list(shared_obj)
        return shared_obj
    
    def __set__(self, obj, value) -> None:
        if not hasattr(obj, self.storage_name):
            self._init_shared_var(obj)
        
        shared_obj = getattr(obj, self.storage_name)
        
        if hasattr(shared_obj, 'value'):
            shared_obj.value = value
        elif isinstance(shared_obj, dict):
            shared_obj.clear()
            shared_obj.update(value)
        elif isinstance(shared_obj, list):
            shared_obj.clear()
            shared_obj.extend(value)
    
    def _init_shared_var(self, obj):
        """初始化共享变量"""
        if not hasattr(obj, '_manager'):
            obj._manager = Manager()
        
        # 根据默认值类型创建共享变量
        if isinstance(self.default, int):
            shared_obj = obj._manager.Value('i', self.default)
        elif isinstance(self.default, float):
            shared_obj = obj._manager.Value('d', self.default)
        elif isinstance(self.default, dict):
            shared_obj = obj._manager.dict()
            shared_obj.update(self.default)
        elif isinstance(self.default, list):
            shared_obj = obj._manager.list()
            shared_obj.extend(self.default)
        else:
            raise TypeError(f"不支持的共享类型: {type(self.default)}")
        
        setattr(obj, self.storage_name, shared_obj)

class SimpleShared:
    """共享基类"""
    
    def __init__(self):
        self._manager = Manager()
        self.lock = self._manager.Lock()
    
    @property
    def manager(self):
        return self._manager

# ================ 使用示例 ================
class MyClass(SimpleShared):
    # 像普通类变量一样定义，但实际是共享的
    count = SharedVar(0)      # 共享整数
    results = SharedVar({})   # 共享字典
    data = SharedVar([])      # 共享列表
    
    def __init__(self):
        super().__init__()
        # 不需要其他初始化代码
    
    def count_add(self):
        with self.lock:
            # 直接操作，就像普通属性一样
            self.count += 1
            self.results[f"item_{self.count}"] = self.count
            self.data.append(self.count)
            return self.count
    
    def get_values(self):
        """获取所有值"""
        return {
            'count': self.count,
            'results': self.results,
            'data': self.data
        }

# ================ 使用Pool的示例 ================
def init_worker(shared_obj):
    """初始化工作进程"""
    global g_obj
    g_obj = shared_obj

def worker(task_id):
    """工作函数"""
    for _ in range(3):
        value = g_obj.count_add()
        print(f"Task {task_id}: count = {value}")
    
    return task_id, g_obj.count

if __name__ == '__main__':
    # 创建实例
    obj = MyClass()
    
    print("初始状态:")
    print(obj.get_values())
    
    # 使用Pool
    with Pool(processes=3) as pool:
        results = pool.map(worker, range(5))
    
    print("\n处理结果:")
    print(results)
    
    print("\n最终状态:")
    print(obj.get_values())
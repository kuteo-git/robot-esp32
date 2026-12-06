from core.utils.provider_loader import load_provider


def create_instance(class_name, *args, **kwargs):
    return load_provider("memory", class_name, "MemoryProvider", "记忆服务", True)(*args, **kwargs)

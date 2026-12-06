from core.providers.vad.base import VADProviderBase
from core.utils.provider_loader import load_provider


def create_instance(class_name: str, *args, **kwargs) -> VADProviderBase:
    """工厂方法创建VAD实例"""
    return load_provider("vad", class_name, "VADProvider", "VAD", False)(*args, **kwargs)

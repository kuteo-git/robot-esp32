from core.providers.asr.base import ASRProviderBase
from core.utils.provider_loader import load_provider


def create_instance(class_name: str, *args, **kwargs) -> ASRProviderBase:
    """工厂方法创建ASR实例"""
    return load_provider("asr", class_name, "ASRProvider", "ASR", False)(*args, **kwargs)

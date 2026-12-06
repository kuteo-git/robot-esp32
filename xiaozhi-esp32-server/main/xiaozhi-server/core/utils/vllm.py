from core.utils.provider_loader import load_provider


def create_instance(class_name, *args, **kwargs):
    return load_provider("vllm", class_name, "VLLMProvider", "VLLM", False)(*args, **kwargs)

from core.utils.provider_loader import load_provider


def create_instance(class_name, *args, **kwargs):
    return load_provider("llm", class_name, "LLMProvider", "LLM", True)(*args, **kwargs)

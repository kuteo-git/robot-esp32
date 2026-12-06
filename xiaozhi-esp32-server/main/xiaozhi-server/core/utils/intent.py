from core.utils.provider_loader import load_provider


def create_instance(class_name, *args, **kwargs):
    return load_provider("intent", class_name, "IntentProvider", "intent", True)(*args, **kwargs)

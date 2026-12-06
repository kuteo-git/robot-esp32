import importlib
import os
import sys


def load_provider(kind, class_name, attr, label, nested):
    """Instantiate the provider module named by a config `type`.

    nested: llm/intent/memory keep one folder per provider (providers/<kind>/<name>/<name>.py);
    asr/tts/vad/vllm keep one file per provider (providers/<kind>/<name>.py).
    """
    parts = (kind, class_name, class_name) if nested else (kind, class_name)
    if os.path.exists(os.path.join("core", "providers", *parts[:-1], f"{parts[-1]}.py")):
        lib_name = ".".join(("core", "providers") + parts)
        if lib_name not in sys.modules:
            sys.modules[lib_name] = importlib.import_module(lib_name)
        return getattr(sys.modules[lib_name], attr)
    raise ValueError(f"不支持的{label}类型: {class_name}，请检查该配置的type是否设置正确")

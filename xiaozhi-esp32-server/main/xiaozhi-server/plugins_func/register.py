from config.logger import setup_logging
from enum import Enum

TAG = __name__

logger = setup_logging()


class ToolType(Enum):
    NONE = (1, "call the tool and do nothing else")
    WAIT = (2, "call the tool and wait for its result")
    CHANGE_SYS_PROMPT = (3, "change the system prompt")
    SYSTEM_CTL = (
        4,
        "system control that changes the conversation flow (exit, music); takes conn",
    )
    IOT_CTL = (5, "IoT device control; takes conn")
    MCP_CLIENT = (6, "MCP client")

    def __init__(self, code, message):
        self.code = code
        self.message = message


class Action(Enum):
    ERROR = (-1, "error")
    NOTFOUND = (0, "function not found")
    NONE = (1, "do nothing")
    RESPONSE = (2, "reply directly")
    REQLLM = (3, "ask the LLM again with the result")
    RECORD = (4, "record the call in the history, no LLM pass")

    def __init__(self, code, message):
        self.code = code
        self.message = message


class ActionResponse:
    def __init__(self, action: Action, result=None, response=None):
        self.action = action  # 动作类型
        self.result = result  # 动作产生的结果
        self.response = response  # nội dung trả lời trực tiếp 


# What the household hears when a tool fails. An exception's own text is for the log:
# read aloud it was "qa_weather() got an unexpected keyword argument 'foo'".
TOOL_FAILED_LINE = "Ui, vụ này tao làm không được rồi, lát thử lại nha!"


def tool_failed(tool_name, e, action=Action.ERROR) -> ActionResponse:
    logger.bind(tag=TAG).error(f"Tool {tool_name} failed: {type(e).__name__}: {e}")
    return ActionResponse(action=action, response=TOOL_FAILED_LINE)


class FunctionItem:
    def __init__(self, name, description, func, type):
        self.name = name
        self.description = description
        self.func = func
        self.type = type


# 初始化函数注册字典
all_function_registry = {}


def register_function(name, desc, type=None):
    """注册函数到函数注册字典的装饰器"""

    def decorator(func):
        all_function_registry[name] = FunctionItem(name, desc, func, type)
        logger.bind(tag=TAG).debug(f"function '{name}' loaded, ready to register and use")
        return func

    return decorator


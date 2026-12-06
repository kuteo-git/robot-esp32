"""Call-device tool"""
import requests
from typing import TYPE_CHECKING

from config.logger import setup_logging
from plugins_func.register import register_function, ToolType, ActionResponse, Action

if TYPE_CHECKING:
    from core.connection import ConnectionHandler

TAG = __name__
logger = setup_logging()

call_device_function_desc = {
    "type": "function",
    "function": {
        "name": "call_device",
        "description": (
            "Nối cuộc gọi thoại giữa hai thiết bị. Gọi tool này khi:\n"
            "1. Gọi đi: người dùng nói 'gọi XX', 'gọi cho XX', 'nối máy với XX', nickname là XX. "
            "Ví dụ: 'gọi bà nội' thì nickname='bà nội'.\n"
            "2. Nghe máy: hệ thống vừa báo 'có cuộc gọi từ XX, có nghe không?' và người dùng nói "
            "'nghe', 'bắt máy', 'đồng ý', nickname là XX trong lời báo.\n"
            "Nếu người dùng không rõ là nghe hay từ chối, đừng gọi call_device mà hỏi lại một lần."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "nickname": {"type": "string", "description": "Tên gợi nhớ của thiết bị muốn gọi, ví dụ: bà nội, phòng khách."},
            },
            "required": ["nickname"],
        },
    },
}


def _request_api(url: str, params: dict, headers: dict) -> requests.Response:
    return requests.get(url, params=params, headers=headers, timeout=10)


def _failed_reply(msg: str) -> ActionResponse:
    return ActionResponse(action=Action.RESPONSE, response=msg)


@register_function("call_device", call_device_function_desc, ToolType.SYSTEM_CTL)
def call_device(conn: "ConnectionHandler", nickname: str):
    caller_mac = conn.headers.get("device-id")
    if not caller_mac:
        return _failed_reply("Không đọc được địa chỉ MAC của máy này")

    api_config = conn.config.get("manager-api", {})
    api_url = api_config.get("url")
    api_secret = api_config.get("secret")
    if not api_url or not api_secret:
        logger.bind(tag=TAG).error("manager-api Config missing")
        return _failed_reply("Cấu hình gọi điện bị thiếu, lát thử lại nha")

    headers = {"Authorization": f"Bearer {api_secret}"}

    # Look up the address book
    try:
        resp = _request_api(
            f"{api_url}/device/address-book/lookup",
            params={"callerMac": caller_mac, "nickname": nickname},
            headers=headers,
        )
        result = resp.json()
    except requests.RequestException as e:
        logger.bind(tag=TAG).error(f"Contact lookup request failed: {e}")
        return _failed_reply("Không tra được danh bạ, lát thử lại nha")

    if result.get("code") != 0 or not result.get("data"):
        return _failed_reply(f"Không thấy thiết bị nào tên '{nickname}'")

    data = result["data"]
    target_mac = data.get("targetMac")
    caller_nickname = data.get("callerNickname")
    has_permission = data.get("hasPermission")

    if not target_mac:
        return _failed_reply(f"Không thấy thiết bị nào tên '{nickname}'")
    if not caller_nickname:
        return _failed_reply("Gọi không được, máy này không có trong danh bạ bên kia")
    if not has_permission:
        return _failed_reply("Gọi không được, máy này không có quyền gọi thiết bị đó")

    # Call the gateway via the Java relay
    try:
        resp = _request_api(
            f"{api_url}/device/call/forward",
            params={"callerMac": caller_mac, "targetMac": target_mac, "callerNickname": caller_nickname},
            headers=headers,
        )
        result = resp.json()
    except requests.RequestException as e:
        logger.bind(tag=TAG).error(f"Failed to forward call request: {e}")
        return _failed_reply("Gọi không được, lát thử lại nha")

    if result.get("code") != 0:
        return _failed_reply(result.get("msg", "Gọi không được"))

    call_data = result.get("data", {})
    if call_data.get("status") == "offline":
        return _failed_reply(call_data.get("message"))

    conn.calling = True
    return ActionResponse(action=Action.NONE, response=f"Đang gọi {nickname} , chờ người ta bắt máy nha")
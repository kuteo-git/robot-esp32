import asyncio
from typing import Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler
from core.handle.textMessageHandler import TextMessageHandler
from core.handle.textMessageType import TextMessageType
from core.providers.tools.device_mcp import handle_mcp_message

TAG = __name__


async def _handle(conn: "ConnectionHandler", payload):
    # The payload is whatever the device sent; a shape the handler cannot read is the device's
    # fault, and this task has nobody waiting on it to report the error.
    mcp_client = getattr(conn, "mcp_client", None)
    if mcp_client is None:
        conn.logger.bind(tag=TAG).info("Ignored an MCP message from a device that did not announce MCP")
        return
    try:
        await handle_mcp_message(conn, mcp_client, payload)
    except Exception as e:
        conn.logger.bind(tag=TAG).warning(
            f"Ignored an MCP message it could not read ({type(e).__name__}: {e}): {str(payload)[:200]}"
        )


class McpTextMessageHandler(TextMessageHandler):
    """MCP消息处理器"""

    @property
    def message_type(self) -> TextMessageType:
        return TextMessageType.MCP

    async def handle(self, conn: "ConnectionHandler", msg_json: Dict[str, Any]) -> None:
        if "payload" in msg_json:
            asyncio.create_task(_handle(conn, msg_json["payload"]))

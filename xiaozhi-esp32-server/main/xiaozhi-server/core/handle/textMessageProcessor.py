import json
import traceback
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.connection import ConnectionHandler
from core.handle.textMessageHandlerRegistry import TextMessageHandlerRegistry
from websockets.exceptions import ConnectionClosed

TAG = __name__

# A device's hello carries its HA token and its LLM key; the log keeps everything else.
SECRET_KEYS = {"api_key", "apikey", "token", "access_token", "refresh_token", "password", "secret",
               "authorization"}


def redacted(value):
    """A copy of a parsed message, fit for the log: every secret field's value replaced."""
    if isinstance(value, dict):
        return {k: "***" if str(k).lower() in SECRET_KEYS and v else redacted(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redacted(v) for v in value]
    return value


class TextMessageProcessor:
    """消息处理器主类"""

    def __init__(self, registry: TextMessageHandlerRegistry):
        self.registry = registry

    async def process_message(self, conn: "ConnectionHandler", message: str) -> None:
        """处理消息的主入口"""
        try:
            # 解析JSON消息
            msg_json = json.loads(message)

            # 处理JSON消息
            if isinstance(msg_json, dict):
                message_type = msg_json.get("type")

                logged = json.dumps(redacted(msg_json), ensure_ascii=False)
                conn.logger.bind(tag=TAG).info(f"Received {message_type} message: {logged}")

                # 获取并执行处理器
                handler = self.registry.get_handler(message_type)
                if handler:
                    try:
                        await handler.handle(conn, msg_json)
                    except ConnectionClosed:
                        raise
                    except Exception as e:
                        # One bad message must not end the session: the connection loop closes
                        # the websocket on any exception, losing the question in flight.
                        conn.logger.bind(tag=TAG).error(
                            f"{message_type} handler failed, message skipped: {e}\n{traceback.format_exc()}"
                        )
                else:
                    conn.logger.bind(tag=TAG).error(f"Received unknown message type: {logged}")
            # 处理纯数字消息
            elif isinstance(msg_json, int):
                conn.logger.bind(tag=TAG).info(f"Received text message: {message}")
                await conn.websocket.send(message)

        except json.JSONDecodeError:
            # 非JSON消息直接转发
            conn.logger.bind(tag=TAG).error(f"Parsed invalid message: {message}")
            await conn.websocket.send(message)

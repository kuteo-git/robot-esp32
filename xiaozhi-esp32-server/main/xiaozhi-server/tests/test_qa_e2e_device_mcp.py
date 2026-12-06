"""E2E (fake providers): a device that offers its own tools over MCP.

The device announces MCP in its hello; the server initialises it, pages through its tool list,
offers the tools to the LLM under sanitised names, and forwards a call back to the device under
the original name. The device's answer, or its error, reaches the LLM and the turn ends.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_device_mcp.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa

MCP_HELLO = {**R1_HELLO, "features": {"mcp": True}}
MCP_HELLO.pop("llm_config", None)
SET_VOLUME = {"name": "self.audio_speaker.set_volume",
              "description": "Đặt âm lượng loa; xem trước bằng self.audio_speaker.get_volume",
              "inputSchema": {"type": "object", "properties": {"volume": {"type": "integer"}},
                              "required": ["volume", 7]}}
GET_VOLUME = {"name": "self.audio_speaker.get_volume", "description": "Đọc âm lượng loa",
              "inputSchema": {"type": "object", "properties": {}}}


async def mcp_request(dev, method, since=0, timeout=8.0):
    """The next MCP request the server sent the device with this method, and its inbox index."""
    def find(ib):
        for i, m in enumerate(ib[since:], since):
            if m.get("type") == "mcp" and isinstance(m.get("payload"), dict) and m["payload"].get("method") == method:
                return i
        return None
    await dev.wait_for(lambda ib: find(ib) is not None, timeout)
    i = find(dev.inbox)
    return dev.inbox[i]["payload"], i + 1


async def answer(dev, req, result):
    await dev.send({"type": "mcp", "payload": {"jsonrpc": "2.0", "id": req["id"], "result": result}})


async def handshake(dev):
    init, at = await mcp_request(dev, "initialize")
    await answer(dev, init, {"protocolVersion": "2024-11-05", "serverInfo": {"name": "r1", "version": "1.7.1"}})
    page1, at = await mcp_request(dev, "tools/list", at)
    await answer(dev, page1, {"tools": [SET_VOLUME], "nextCursor": "p2"})
    page2, at = await mcp_request(dev, "tools/list", at)
    assert page2.get("params", {}).get("cursor") == "p2", page2
    await answer(dev, page2, {"tools": [GET_VOLUME, "not a tool"]})
    return at


async def device_tool_round_trip():
    def script(u, n, d):
        if d[-1].get("role") == "tool":
            return f"Xong, loa báo {d[-1]['content']}."
        return [("tool", "self_audio_speaker_set_volume", '{"volume": 30}')]
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect(hello=MCP_HELLO)
        at = await handshake(dev)
        import asyncio
        await asyncio.sleep(0.5)
        mark = len(dev.inbox)
        await dev.say("vặn nhỏ loa xuống")
        call, at = await mcp_request(dev, "tools/call", max(at, mark))
        assert call["params"] == {"name": "self.audio_speaker.set_volume", "arguments": {"volume": 30}}, call
        await answer(dev, call, {"content": [{"type": "text", "text": "volume=30"}]})
        await dev.until_tts_stop(since=mark)
        names = [f["function"]["name"] for f in llm.last_functions or []]
        assert "self_audio_speaker_set_volume" in names and "self_audio_speaker_get_volume" in names, names
        desc = next(f["function"]["description"] for f in llm.last_functions
                    if f["function"]["name"] == "self_audio_speaker_set_volume")
        assert "self_audio_speaker_get_volume" in desc, f"the description still names the raw tool: {desc}"
        assert any("volume=30" in (t or "") for t in dev.texts_spoken(mark)), dev.brief()
        await dev.close()
    print("  a device tool is listed, called under its own name, and its answer is spoken")


async def device_tool_error_ends_the_turn():
    def script(u, n, d):
        if d[-1].get("role") == "tool":
            return "Loa không chịu đổi âm lượng."
        if u == "vặn to hết cỡ":
            return [("tool", "self_audio_speaker_set_volume", '{"volume": 300}')]
        return "Ừ."
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect(hello=MCP_HELLO)
        at = await handshake(dev)
        import asyncio
        await asyncio.sleep(0.5)
        mark = len(dev.inbox)
        await dev.say("vặn to hết cỡ")
        call, _ = await mcp_request(dev, "tools/call", max(at, mark))
        await dev.send({"type": "mcp", "payload": {"jsonrpc": "2.0", "id": call["id"],
                                                    "error": {"code": -32602, "message": "volume out of range"}}})
        await dev.until_tts_stop(since=mark)
        spoken = " ".join(t or "" for t in dev.texts_spoken(mark))
        assert spoken.strip(), dev.brief()
        assert "out of range" not in spoken, f"the device's raw error was read out: {spoken}"
        mark = len(dev.inbox)
        await dev.say("thôi được rồi")
        await dev.until_tts_stop(since=mark)
        await dev.close()
    print("  a device tool error ends the turn without reading the raw error")


if __name__ == "__main__":
    run_all((device_tool_round_trip, device_tool_error_ends_the_turn))

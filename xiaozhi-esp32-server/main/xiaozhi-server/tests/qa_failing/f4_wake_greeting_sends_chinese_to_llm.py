"""F4: with enable_greeting on (the tracked config.yaml default), a typed/ASR wake word makes the
server ask the LLM a Chinese question: startToChat(conn, "嘿，你好呀") in
core/handle/textHandler/listenMessageHandler.py. The model sees a Chinese user turn and may answer
in Chinese, which the Vietnamese TTS then speaks wrongly. R15 ("nothing the server sends the LLM is
Chinese") missed this literal because it sits outside a prompt or tool description.

Run from the xiaozhi-server dir: python tests/qa_failing/f4_wake_greeting_sends_chinese_to_llm.py
Exits non-zero while the bug exists.
"""
import os, re, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from qa_harness import *  # noqa

HAN = re.compile(r"[一-鿿]")


async def wake_with_greeting():
    llm = FakeLLM(lambda u, n, d: "Ừ, nghe nè.")
    async with QAServer(llm, overrides={"enable_greeting": True}) as srv:
        dev = await srv.connect()
        await dev.say("Alexa")
        await dev.until_tts_stop()
        sent = [m.get("content") or "" for d in llm.dialogues for m in d[-1:]]
        assert llm.calls >= 1, "the greeting no longer asks the LLM at all"
        han = [s for s in sent if HAN.search(s)]
        assert not han, f"the LLM was sent Chinese: {han}"
        await dev.close()


if __name__ == "__main__":
    run_all((wake_with_greeting,))

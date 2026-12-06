"""F7: a hello whose ha_config (or audio_params) is not an object gets no welcome and no close.

helloHandle does ha_config.get("base_url") on whatever the device sent; a string or list raises
AttributeError, the text-message processor logs "hello handler failed, message skipped" and the
session stays open without ever sending the welcome, so the device waits until the idle timeout.
Other odd fields (llm_config, features, text_only) are tolerated. Not new in the follow-up pass.

Run from the xiaozhi-server dir: python tests/qa_failing/f7_hello_with_non_object_config_gets_no_welcome.py
Exits non-zero while the bug exists.
"""
import os, sys, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from qa_harness import *  # noqa


async def odd_hello_is_still_welcomed():
    bad = []
    for field, value in (("ha_config", "x"), ("ha_config", [1]), ("audio_params", "x")):
        h = copy.deepcopy(R1_HELLO)
        h[field] = value
        async with QAServer(FakeLLM(lambda u, n, d: "Ừ.")) as srv:
            dev = await srv.connect(h, hello_wait=False)
            try:
                await dev.wait_for(lambda ib: any(m.get("type") == "hello" for m in ib), 3)
            except BaseException:
                bad.append((field, value))
            await dev.close()
    assert not bad, f"no welcome (and no close) for: {bad}"


if __name__ == "__main__":
    run_all((odd_hello_is_still_welcomed,))

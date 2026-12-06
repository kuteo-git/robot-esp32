"""Q-case: a typed or recognised exit command is matched case-sensitively.

Expected: "Tạm biệt." (how Whisper capitalises a one-phrase utterance) ends the session exactly
like "tạm biệt." -- the same goes for config entries written with a capital or a space.
Actual: check_direct_exit compares remove_punctuation_and_length(text) with the raw config entry,
and that helper only strips punctuation and spaces: "Tạm biệt!" -> "Tạmbiệt" != "tạmbiệt", and a
spaced entry such as "tạm biệt" can never match. (The wake-word list carries "Alexa", "alexa",
"ALEXA" for the same reason.) The exit tool still catches it through the LLM, one turn later.

Run: services/.venv-xiaozhi/bin/python tests/qa_failing/test_exit_command_case.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qa_harness import *  # noqa


async def main():
    llm = FakeLLM(lambda u, n, d: "x.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("Tạm biệt!")
        closed = await dev.wait_closed(5)
        assert closed and llm.calls == 0, f"capitalised exit command did not end the session: {dev.brief()}"
        await dev.close()

if __name__ == "__main__":
    run(main())
    print("ok")

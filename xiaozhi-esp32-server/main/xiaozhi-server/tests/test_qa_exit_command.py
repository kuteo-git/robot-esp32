"""Exit commands match whatever the case, punctuation or spacing (QA Q4).

check_direct_exit compared the punctuation-stripped text with the raw config entry, so
"Tạm biệt!" (how Whisper capitalises a one-phrase utterance) did not match "tạmbiệt", and an entry
written "tạm biệt" could never match. The LLM exit tool still ended it, one LLM turn later.

Run: services/.venv-xiaozhi/bin/python tests/test_qa_exit_command.py
"""
import os, sys, unicodedata
from types import SimpleNamespace
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qa_harness import *  # noqa
import core.handle.intentHandler as ih


async def capitalised_exit_ends_the_session_without_llm():
    llm = FakeLLM(lambda u, n, d: "x.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("Tạm biệt!")
        closed = await dev.wait_closed(5)
        assert closed and llm.calls == 0, f"capitalised exit command did not end the session: {dev.brief()}"
        await dev.close()


async def both_sides_are_normalised():
    async def no_stt(conn, text):
        pass
    ih.send_stt_message = no_stt

    async def exits(text, commands):
        closed = []

        async def close():
            closed.append(True)
        conn = SimpleNamespace(cmd_exit=commands, close=close,
                               logger=SimpleNamespace(bind=lambda **k: SimpleNamespace(info=lambda *a: None)))
        return await ih.check_direct_exit(conn, text) and closed == [True]

    nfd = unicodedata.normalize("NFD", "tạm biệt")
    cases = [
        ("Tạm biệt!", ["tạmbiệt"], True),
        ("tạm biệt", ["Tạm Biệt."], True),
        ("  TẠM BIỆT…  ", ["tạm biệt"], True),
        (nfd, ["tạm biệt"], True),
        ("Thoát.", ["thoát"], True),
        ("tạm biệt mày ơi", ["tạm biệt"], False),
        ("", ["tạm biệt"], False),
        ("!!!", ["?"], False),
        ("thời tiết", ["tạm biệt", "thoát"], False),
    ]
    bad = [(t, c, want) for t, c, want in cases if await exits(t, c) != want]
    assert not bad, f"wrong exit decisions: {bad}"


if __name__ == "__main__":
    run_all((capitalised_exit_ends_the_session_without_llm, both_sides_are_normalised))

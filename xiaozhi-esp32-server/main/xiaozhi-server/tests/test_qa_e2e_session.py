"""E2E (fake providers): the session around the turns.

A spoken turn through ASR (listen start / opus frames / stop), the wake word with no greeting,
the typed exit command, the exit tool, the idle goodbye (R1 streams silence; the server says
goodbye after close_connection_no_voice_time and closes), and barge-in by typing while it speaks.
Run: services/.venv-xiaozhi/bin/python tests/test_qa_e2e_session.py
"""
import os, sys, asyncio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qa_harness import *  # noqa
import websockets.exceptions


async def spoken_turn_through_asr():
    llm = FakeLLM(lambda u, n, d: "Nghe rõ rồi.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        FakeASR.text = "bật đèn phòng khách"
        await dev.send({"type": "listen", "mode": "manual", "state": "start"})
        for pkt in opus_silence(25):
            await dev.send(pkt)
        await asyncio.sleep(0.4)
        mark = len(dev.inbox)
        await dev.send({"type": "listen", "mode": "manual", "state": "stop"})
        await dev.until_tts_stop(since=mark)
        stt = [m for m in dev.inbox[mark:] if m["type"] == "stt"]
        assert stt and stt[0]["text"] == "bật đèn phòng khách", dev.brief()
        assert dev.texts_spoken(mark) == ["Nghe rõ rồi"], dev.texts_spoken(mark)
        assert llm.dialogues[0][-1]["content"] == "bật đèn phòng khách"
        await dev.close()


async def auto_mode_voice_turns_back_to_back():
    """The R1's real mode: listen start (auto), voice frames, silence frames, ASR, answer; twice."""
    llm = FakeLLM(lambda u, n, d: f"Nghe được {u}.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        pkt = opus_silence(1)[0]
        for q in ("bật đèn", "tắt quạt"):
            FakeASR.text = q
            mark = len(dev.inbox)
            await dev.send({"type": "listen", "mode": "auto", "state": "start"})
            FakeVAD.voice = True
            for _ in range(30):
                await dev.send(pkt)
                await asyncio.sleep(0.01)
            FakeVAD.voice = False
            for _ in range(30):
                await dev.send(pkt)
                await asyncio.sleep(0.01)
            await dev.until_tts_stop(since=mark, timeout=8)
            assert dev.texts_spoken(mark) == [f"Nghe được {q}"], (q, dev.brief())
            stts = [m["text"] for m in dev.inbox[mark:] if m["type"] == "stt"]
            assert stts == [q], stts
        assert llm.calls == 2, f"phantom turns: {llm.calls} LLM calls for 2 phrases"
        await dev.close()


async def wake_word_without_greeting_calls_no_llm():
    llm = FakeLLM(lambda u, n, d: "không nên gọi.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("Alexa")
        await dev.until_tts_stop()
        assert llm.calls == 0, llm.calls
        await dev.close()


async def typed_exit_command_closes():
    llm = FakeLLM(lambda u, n, d: "x.")
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("tạm biệt!")  # punctuation and spacing must not matter
        assert await dev.wait_closed(6), dev.brief()
        assert llm.calls == 0
        await dev.close()


async def exit_tool_says_goodbye_then_closes():
    def script(u, n, d):
        return [("tool", "handle_exit_intent", '{"say_goodbye": "Tạm biệt nha"}')]
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        dev = await srv.connect()
        await dev.say("thôi nghỉ đi")
        assert await dev.wait_closed(8), dev.brief()
        assert "Tạm biệt nha" in dev.texts_spoken(), dev.brief()
        assert dev.count("tts", "stop") >= 1, dev.brief()
        await dev.close()


async def idle_silence_ends_with_goodbye_then_close():
    llm = FakeLLM(lambda u, n, d: "Tạm biệt nha, hẹn gặp lại.")
    async with QAServer(llm, {"close_connection_no_voice_time": 1}) as srv:
        dev = await srv.connect()
        pkts = opus_silence(1)
        t0 = time.monotonic()
        while not dev.closed and time.monotonic() - t0 < 12:
            try:
                await dev.send(pkts[0])  # the R1 streams silence while listening
            except websockets.exceptions.ConnectionClosed:
                break  # the server closed between the check and the send
            await asyncio.sleep(0.06)
        assert await dev.wait_closed(5), dev.brief()
        assert llm.calls == 1 and llm.dialogues[0][-1]["content"] == srv.config["end_prompt"]["prompt"], llm.dialogues
        assert any("Tạm biệt" in (t or "") for t in dev.texts_spoken()), dev.brief()
        await dev.close()
        # the R1 reconnects under the same device id and is answered as normal
        dev2 = await srv.connect()
        await dev2.say("chào lại")
        await dev2.until_tts_stop()
        assert dev2.texts_spoken(), dev2.brief()
        await dev2.close()


async def typing_while_speaking_interrupts():
    def script(u, n, d):
        if n == 1:
            return [("text", "Câu dài một. "), ("sleep", 0.4), ("text", "Câu dài hai. "), ("sleep", 0.4),
                    ("text", "Câu dài ba. "), ("sleep", 0.4), ("text", "Câu dài bốn.")]
        return "Câu mới."
    llm = FakeLLM(script)
    async with QAServer(llm) as srv:
        FakeTTS.delay = 0.1
        dev = await srv.connect()
        await dev.say("kể đi")
        await dev.wait_for(lambda ib: any(m.get("type") == "tts" and m.get("state") == "sentence_start" for m in ib))
        mark = len(dev.inbox)
        await dev.say("đổi chuyện")
        await dev.wait_for(lambda ib: any(m.get("type") == "tts" and m.get("state") == "sentence_start"
                                          and m.get("text") == "Câu mới" for m in ib[mark:]))
        await asyncio.sleep(1.5)
        after = [t for t in dev.texts_spoken(mark) if t != "Câu mới"]
        assert not any("Câu dài" in (t or "") and t not in ("Câu dài một",) for t in after[1:]), after
        await dev.close()


async def live_like_sounds_turn_and_goodbye():
    """The household's real toggles: thinking loop, listen ding, goodbye file, wake ding."""
    ov = {"thinking_loop_sound": True, "thinking_loop_sound_file": "config/assets/thinking/loading.mp3",
          "thinking_loop_gain_db": 0, "listen_start_sound": True, "listen_start_voice": "config/assets/listen_ding.wav",
          "exit_goodbye_sound": True, "exit_goodbye_voice": "config/assets/goodbye.wav",
          "wakeup_awake_sound": True, "wakeup_awake_voice": "config/assets/tts_notify_loud.mp3"}
    def script(u, n, d):
        return [("sleep", 0.8), ("text", "Trả lời sau khi nghĩ.")]
    llm = FakeLLM(script)
    async with QAServer(llm, ov) as srv:
        dev = await srv.connect()
        await dev.say("Alexa")
        await dev.until_tts_stop()
        assert dev.audio_frames > 0, "the wake ding was not sent"
        mark, frames0 = len(dev.inbox), dev.audio_frames
        await dev.say("nghĩ đi")
        await dev.until_tts_stop(since=mark)
        assert dev.texts_spoken(mark) == ["Trả lời sau khi nghĩ"], dev.brief()
        assert dev.audio_frames - frames0 > 10, "thinking loop + answer + ding should produce many frames"
        # after the turn the thinking loop must be silent: no frames arrive on their own
        await asyncio.sleep(0.2)
        n0 = dev.audio_frames
        await asyncio.sleep(1.5)
        assert dev.audio_frames == n0, f"{dev.audio_frames - n0} audio frames after the turn ended (thinking loop leaked)"
        # exit by typed command plays the goodbye file and closes
        await dev.say("thoát")
        assert await dev.wait_closed(8), dev.brief()
        await dev.close()


if __name__ == "__main__":
    run_all((spoken_turn_through_asr, auto_mode_voice_turns_back_to_back, wake_word_without_greeting_calls_no_llm, typed_exit_command_closes,
              exit_tool_says_goodbye_then_closes, idle_silence_ends_with_goodbye_then_close,
              typing_while_speaking_interrupts, live_like_sounds_turn_and_goodbye))

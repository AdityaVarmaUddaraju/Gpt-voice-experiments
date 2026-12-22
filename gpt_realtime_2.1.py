import asyncio
import base64
from collections import deque
import json
import os
import threading

import sounddevice as sd
import websockets
from dotenv import load_dotenv

load_dotenv()

SAMPLE_RATE = 24000  # OpenAI Realtime PCM16 audio is 24 kHz mono
CHANNELS = 1
SAMPLE_WIDTH = 2  # int16 = 2 bytes per sample
BYTES_PER_MS = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH // 1000  # 48 bytes/ms
CHUNK_MS = 20
CHUNK_FRAMES = SAMPLE_RATE * CHUNK_MS // 1000  # 480 samples (960 bytes)

MODEL = os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime-2.1")
VOICE = os.getenv("OPENAI_REALTIME_VOICE", "marin")
INSTRUCTIONS = (
    "You are a helpful, friendly, and concise voice assistant. "
    "Keep your responses natural and conversational."
)


class AudioPlayer:
    """Thread-safe PCM16 streaming playback buffer with played-duration tracking."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._current_item_id: str | None = None
        self._played_bytes = 0

    def add(self, item_id: str | None, pcm_bytes: bytes) -> None:
        with self._lock:
            if item_id != self._current_item_id:
                self._current_item_id = item_id
                self._played_bytes = 0
            self._buffer.extend(pcm_bytes)

    def interrupt(self) -> tuple[str | None, int, bool]:
        """Stop playback immediately and return (item_id, played_ms, had_buffered_audio)."""
        with self._lock:
            item_id = self._current_item_id
            played_ms = self._played_bytes // BYTES_PER_MS
            had_buffered = len(self._buffer) > 0
            self._buffer.clear()
            self._current_item_id = None
            self._played_bytes = 0
        return item_id, played_ms, had_buffered

    def read(self, nbytes: int) -> bytes:
        with self._lock:
            chunk = bytes(self._buffer[:nbytes])
            del self._buffer[:nbytes]
            self._played_bytes += len(chunk)
        if len(chunk) < nbytes:
            chunk += b"\x00" * (nbytes - len(chunk))
        return chunk


async def send_mic_audio(
    ws: websockets.ClientConnection, audio_queue: asyncio.Queue[bytes]
) -> None:
    while True:
        chunk = await audio_queue.get()
        event = {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(chunk).decode("ascii"),
        }
        await ws.send(json.dumps(event))


async def receive_server_events(
    ws: websockets.ClientConnection, player: AudioPlayer
) -> None:
    transcript_open = False
    active_response_id: str | None = None
    current_content_index = 0
    canceled_response_ids: deque[str] = deque(maxlen=20)

    async for raw_message in ws:
        event = json.loads(raw_message)
        event_type = event.get("type")

        if event_type == "session.created":
            print(f"Connected to {MODEL} (voice: {VOICE}). Start speaking! Press Ctrl+C to stop.")

        elif event_type == "session.updated":
            print("Session configured.")

        elif event_type == "response.created":
            response = event.get("response", {})
            active_response_id = response.get("id")

        elif event_type == "response.done":
            response = event.get("response", {})
            if response.get("id") == active_response_id:
                active_response_id = None

        elif event_type == "input_audio_buffer.speech_started":
            interrupted_item_id, played_ms, had_buffered = player.interrupt()
            was_generating = active_response_id is not None

            if transcript_open:
                print()
                transcript_open = False

            if was_generating:
                canceled_response_ids.append(active_response_id)
                active_response_id = None
                await ws.send(json.dumps({"type": "response.cancel"}))

            if interrupted_item_id and (was_generating or had_buffered) and played_ms > 0:
                await ws.send(
                    json.dumps(
                        {
                            "type": "conversation.item.truncate",
                            "item_id": interrupted_item_id,
                            "content_index": current_content_index,
                            "audio_end_ms": played_ms,
                        }
                    )
                )
                print(f"\n[Interrupted at {played_ms}ms — listening...]", flush=True)
            else:
                print("\n[You speaking...]", flush=True)

        elif event_type == "response.output_audio.delta":
            if event.get("response_id") in canceled_response_ids:
                continue
            delta = event.get("delta")
            if delta:
                current_content_index = event.get("content_index", 0)
                player.add(event.get("item_id"), base64.b64decode(delta))

        elif event_type == "response.output_audio_transcript.delta":
            if event.get("response_id") in canceled_response_ids:
                continue
            if not transcript_open:
                print("AI: ", end="", flush=True)
                transcript_open = True
            print(event.get("delta", ""), end="", flush=True)

        elif event_type == "response.output_audio_transcript.done":
            if event.get("response_id") in canceled_response_ids:
                continue
            if transcript_open:
                print()
                transcript_open = False

        elif event_type == "error":
            err = event.get("error", {})
            # Ignore harmless race when a response finishes just before response.cancel arrives.
            if err.get("code") == "response_cancel_not_active":
                continue
            print(f"\n[API Error] {err.get('message', event)}")


async def run_voice_agent() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not found. Check your .env file.")

    url = f"wss://api.openai.com/v1/realtime?model={MODEL}"
    headers = {"Authorization": f"Bearer {api_key}"}

    loop = asyncio.get_running_loop()
    audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
    player = AudioPlayer()

    def on_mic_input(indata, frames, time_info, status) -> None:
        if status:
            print(f"\n[Mic warning] {status}")
        loop.call_soon_threadsafe(audio_queue.put_nowait, bytes(indata))

    def on_speaker_output(outdata, frames, time_info, status) -> None:
        if status:
            print(f"\n[Speaker warning] {status}")
        outdata[:] = player.read(len(outdata))

    print("Tip: Use headphones so speaker output doesn't echo back into your mic.\n")

    async with websockets.connect(url, additional_headers=headers) as ws:
        session_update = {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": INSTRUCTIONS,
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                        "turn_detection": {
                            "type": "server_vad",
                            "interrupt_response": True,
                        },
                    },
                    "output": {
                        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                        "voice": VOICE,
                    },
                },
            },
        }
        await ws.send(json.dumps(session_update))

        with (
            sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=CHUNK_FRAMES,
                channels=CHANNELS,
                dtype="int16",
                callback=on_mic_input,
            ),
            sd.RawOutputStream(
                samplerate=SAMPLE_RATE,
                blocksize=CHUNK_FRAMES,
                channels=CHANNELS,
                dtype="int16",
                callback=on_speaker_output,
            ),
        ):
            sender = asyncio.create_task(send_mic_audio(ws, audio_queue))
            receiver = asyncio.create_task(receive_server_events(ws, player))
            try:
                await asyncio.gather(sender, receiver)
            finally:
                sender.cancel()
                receiver.cancel()


def main() -> None:
    try:
        asyncio.run(run_voice_agent())
    except KeyboardInterrupt:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()

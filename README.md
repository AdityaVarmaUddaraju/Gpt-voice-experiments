# realtime-experiments

A Python voice agent that lets you talk through your microphone and hear responses from OpenAI's **`gpt-realtime-2.1`** model over the Realtime WebSocket API, with full barge-in / interruption support.

## Features

- Direct WebSocket connection to OpenAI's Realtime GA API (`wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1`)
- Full-duplex 24 kHz mono PCM16 audio streaming using `sounddevice` (no `numpy` required)
- Server-side VAD turn detection (`server_vad`)
- Barge-in / interruption handling:
  - Stops local playback immediately when speech is detected
  - Sends `response.cancel` to stop in-progress generation
  - Sends `conversation.item.truncate` with exact played milliseconds (`audio_end_ms`) so conversation history matches what you actually heard
  - Drops stale audio and transcript chunks from canceled responses
- Live console transcripts of AI responses

## Requirements

- Python `>=3.15` (see [.python-version](.python-version))
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI API key with access to `gpt-realtime-2.1`
- Microphone and speaker/headphones (headphones recommended to avoid echo triggering VAD)

## Setup

1. Install dependencies:

   ```bash
   uv sync
   ```

2. Create a `.env` file in the project root with your API key:

   ```env
   OPENAI_API_KEY=sk-...
   ```

   Optional overrides:

   ```env
   OPENAI_REALTIME_MODEL=gpt-realtime-2.1
   OPENAI_REALTIME_VOICE=marin
   ```

## Usage

```bash
uv run python gpt_realtime_2.1.py
```

Start speaking once you see the connected message. You can interrupt the AI mid-sentence by speaking. Press `Ctrl+C` to exit.

> **macOS note:** Grant microphone permission to your terminal app when prompted.

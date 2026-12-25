# Companion

A 3D anime character who reacts to you through your webcam. This folder holds the app,
built in phases (see [ROADMAP.md](ROADMAP.md)).

**Phase 1 (current): gesture companion.** Show a hand sign to the camera and she reacts.
Wave and she waves back. Give a thumbs up and she smiles and nods. Her eyes and head follow your hand.

**Phase 3a: text chat.** Type to her in the Chat panel. A local AI model (through Ollama) writes
her replies, and her face follows the emotion of each sentence. Nothing leaves your Mac.

**Phase 3b: her voice.** She says each sentence out loud with a local voice
(Kokoro), and her mouth moves with the sound.

**Phase 3c (in progress): push-to-talk.** Hold the mic button (or Space) and talk to her. A local
Whisper model turns what you said into text, and she answers out loud.

## How it fits together

```
Webcam -> backend (Python)                          -> frontend (browser)
          OpenCV reads frames                          React + MUI panels
          MediaPipe finds hands + gestures   --WS-->   three.js + three-vrm draws her
          wave detection + smoothing                   reactions, blinking, eye contact
```

- **backend/**: FastAPI app. A background thread reads the camera, runs MediaPipe's Gesture
  Recognizer, and turns its per-frame guesses into clean events (`wave`, `thumbs_up`, ...).
  Results stream to the browser over the WebSocket at `/ws/vision`. A live camera preview
  with landmarks drawn on it is at `/api/video`.
- **backend/chat/**: chat with a local model. `brain.py` talks to Ollama, `persona.py` is her
  personality and emotion tags, `sentences.py` splits the streamed reply into tagged sentences.
  Replies stream to the browser over the WebSocket at `/ws/chat`.
- **backend/voice/**: speech. `stt.py` turns your push-to-talk recording into text with
  faster-whisper. `tts.py` turns each sentence of hers into a WAV with Kokoro, while the
  rest of the reply is still being written.
- **frontend/**: Vite + React + TypeScript. `src/character/` holds the 3D code, and
  `src/character/reactions.ts` is where each reaction's pose lives. `src/chat/` and
  `src/components/ChatPanel.tsx` are the chat. `src/voice/` records push-to-talk, plays her voice in order and
  keeps each sentence's face in step with its audio.

## One-time setup

Everything comes from public registries (PyPI and npm). If your shell is set up to use a
company package mirror, clear that first in the terminal you'll use for this project:

```bash
unset UV_INDEX_URL UV_DEFAULT_INDEX NPM_CONFIG_REGISTRY
```

**Tools:** Python 3.12, [uv](https://docs.astral.sh/uv/) (`brew install uv`), Node 18+.

**Backend:**

```bash
cd companion/backend
uv sync                                  # creates .venv and installs dependencies
uv run python scripts/download_model.py  # downloads MediaPipe's gesture model (~8 MB)
```

**Frontend:**

```bash
cd companion/frontend
npm install
```

**Character model:** save a `.vrm` file as `frontend/public/models/character.vrm`.
VRoid Studio (free) lets you design your own. You can also pick a file in the app instead.

**Chat model (Phase 3):** install [Ollama](https://ollama.com), then download a model:

```bash
ollama pull llama3.2   # about 2 GB; run it again later to update the model
```

The Ollama app (or `ollama serve`) must be running while you chat. To use another model, start
the backend with `OLLAMA_MODEL=<name>`. Her name comes from `COMPANION_NAME` (default: Nova).

**Her voice (Phase 3b):** install the voice package, then download the voice model (about 340 MB,
from the kokoro-onnx GitHub releases) into `backend/models/`:

```bash
cd backend
uv sync
uv run python scripts/download_voice.py
```

Settings: `TTS_VOICE` picks her voice. It is one of Kokoro's built-in voices (`af_heart`,
`af_bella`, `af_nicole`, `af_sky`, `bf_emma`, ...) or a mix of them with relative weights. The
default is `af_nicole:50,af_bella:50`, half Nicole (soft) and half Bella (warm). `TTS_SPEED`
(default `1.0`) sets her pace, and `TTS_ENABLED=false` turns her voice off.

**Push-to-talk (Phase 3c):** `uv sync` also installs faster-whisper. Then download the speech
recognition model (about 480 MB, from Hugging Face) into `backend/models/whisper-small.en/`:

```bash
uv run python scripts/download_hearing.py
```

`WHISPER_MODEL=base.en` picks a smaller, faster model (about 145 MB; run the download again with
the same setting). It runs on Apple's GPU (MPS) when it can and falls back to the CPU;
`WHISPER_DEVICE=cpu` forces the CPU. `STT_ENABLED=false` turns push-to-talk off. The browser asks for microphone
access the first time you use it.

## Running it

Use two terminals:

```bash
# Terminal 1
cd companion/backend
uv run uvicorn main:app --reload --port 8000

# Terminal 2
cd companion/frontend
npm run dev
```

Open http://localhost:5173.

The first time the backend opens the camera, macOS asks whether your terminal app may use
it. Allow it, then restart the backend.

**Wrong camera?** Macs number cameras in no fixed order. If the preview shows the wrong one
(or nothing), pick another by number:

```bash
CAMERA_INDEX=1 uv run uvicorn main:app --reload --port 8000
```

**Left and right swapped?** The backend swaps MediaPipe's hand labels by default, because they
came out reversed on the mirrored webcam feed. If yours come out wrong, turn that off with
`SWAP_HANDEDNESS=false`.

Other settings (`FRAME_WIDTH`, `FRAME_HEIGHT`, `MAX_HANDS`, `JPEG_QUALITY`, `MODEL_PATH`)
work the same way. See `backend/settings.py`.

## Chatting with her

Type in the **Chat** panel and press Enter (Shift+Enter for a new line). While the model is writing
she looks up and to the side with her Thinking face. Then each sentence of her reply appears with
its own expression, and she nods as each one starts. If Ollama isn't running or the model isn't
downloaded, the panel says what to run; press **Check again** afterwards.

The first reply after starting Ollama is slower, because the model has to load into memory first.
After that it stays loaded for 30 minutes.

When her voice is set up, the **Voice** switch in the Chat panel is on. Each sentence then appears
when she starts saying it, and her mouth opens with the loudness of her voice, with a small nod on
stressed words. Turn the switch off for text only. If the voice isn't installed the panel says what
to run, and she replies in text.

**Talking to her:** hold the mic button next to Send, or hold Space when you're not typing in the
message box. While you hold it she stops talking, looks at you with her Listening face and nods now
and then. Let go and your words appear in the chat (after a moment of "Hearing you"), then she
answers. The microphone is only open while you hold the button.

## Viewing her

Use the **Face / Upper body / Full body** buttons at the bottom-left. The camera fits itself to your
model's skeleton, so tall and short models both stay in frame. Drag to rotate, scroll to zoom,
right-drag to pan. Click the selected framing button again to snap back. **Hide panel** gives her
the whole window.

## Gestures

| Gesture | She... |
|---|---|
| Wave (open hand, side to side) | waves back |
| Thumbs up | smiles and nods |
| Thumbs down | looks sad |
| Peace sign | does a peace sign and winks |
| Fist | looks surprised |
| Point up | looks up |
| "I love you" sign (thumb, index and pinky up; middle and ring folded) | sways happily |
| Open palm, held still | raises her hand for a high five |

A gesture has to be held for about a third of a second to count, so brief flickers are
ignored. The open palm needs a bit longer and must be still, so a wave doesn't trigger it.

## Facial expressions

The **Expressions** panel lists what your model can actually do. Click one to preview it.

- **Working** (filled): moves the face.
- **(auto)**: the model left this emotion empty, so the app connected it to a face shape with a
  matching name (for example a shape called "Blink Happy" becomes `happy`).
- **Empty in this model** (greyed out): the expression exists but is connected to nothing.
- **Stand-ins**: when a reaction wants an expression the model lacks, a substitute is used
  (an "O" mouth for `surprised`, for example) or it is skipped.

Many converted models only have working mouth shapes and blinks. The real fix is in the model:

1. **Edit it in Blender** with the free VRM Add-on for Blender. Sculpt or reuse shape keys
   (smile, sad brows, angry brows, wide eyes), then connect them to the Joy / Sorrow / Angry / Fun /
   Surprised expressions and re-export.
2. **Or use UniVRM in Unity** to edit the BlendShape clips the same way.
3. **Or make the character in VRoid Studio**, which exports a full set of working expressions.

Phase 2 (mirror mode) will drive her face from yours, which also needs those expressions to exist.

## Tests

```bash
cd companion/backend && uv run pytest
cd companion/frontend && npm test && npm run typecheck
```

## Tuning the poses

The reaction poses are hand-written numbers, and every model is a little different. If an
arm goes through her body or a palm faces the wrong way, edit `frontend/src/character/reactions.ts`.
`frontend/src/character/pose.ts` explains which way each axis turns. Vite reloads the page
when you save.

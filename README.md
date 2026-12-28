# Computer Vision Python

This repo is a set of computer vision projects in Python. It started as simple webcam hand tracking. It has grown into **NOVA** (Neural Omniscience & Virtual Ascension): a digital intelligence evolving toward superintelligence, shown as a 3D anime character who sees you through your webcam, talks with you out loud, and reacts in real time.

Everything runs locally and uses public open-source libraries. The main ones are OpenCV, MediaPipe, FastAPI, React, three.js, Ollama, Kokoro and faster-whisper.

## What's here

| Folder | What it is | Status |
|---|---|---|
| [`HandTracking/`](HandTracking/) | The original hand tracking scripts, built with OpenCV and MediaPipe | Done, kept as a reference |
| [`companion/`](companion/) | NOVA, the companion app: gestures, conversation by voice, body language, seeing your face and body, the things you show her, and remembering you and who you are | Phases 1, 3 and 4 done; Phases 5 (attention), 6 (visual intelligence) and 7 (memory) built and being tried |
| [`avatar-customization/`](avatar-customization/) | Blender scripts that restyle the companion's 3D model | v10 done |

### HandTracking

These are small, heavily commented scripts that show how webcam hand tracking works:

- `HandTrackingMin.py` is the minimal version. It opens the webcam, finds hands with MediaPipe, draws the 21 landmarks on each one, and shows the frame rate.
- `HandTrackingModule.py` packages that into a reusable module.

The scripts open camera index `1`. If you see the wrong camera or a black window, change it to `0`.

### Companion

NOVA is a 3D anime character in your browser. She is not an assistant that automates tasks: she is a curious digital mind of her own, and you talk with her rather than give her errands.

- **Gestures:** show a hand sign to the webcam and she answers with her whole body. She waves back, gives a thumbs up with a nod, makes a peace sign and winks, raises a finger when you point up, and holds up her palm for a high five until you lower yours. She mirrors you, answering with the hand on the same side.
- **Conversation:** type, hold a key to talk, or switch on hands-free and just talk. A local chat model (Ollama) writes her replies, Kokoro gives her a voice, and Whisper hears you. You can interrupt her, and she keeps notes so she remembers the conversation.
- **Body language:** a relaxed resting pose with breathing, weight shifts and small hand movements. Her lips form the vowels she is saying, her face follows the emotion of each sentence, and she nods on stressed words.

How it works: a Python backend (FastAPI + MediaPipe) reads the camera and recognizes gestures, and runs the chat model, voice and speech recognition. It streams everything over WebSockets to a React frontend, where an animation controller layers idle motion, conversation, gestures, face and gaze, and three.js and three-vrm draw her.

Setup, running and troubleshooting are in [companion/README.md](companion/README.md).

The app is built in phases ([companion/ROADMAP.md](companion/ROADMAP.md)):

- **Phase 1: Gesture companion**: reacts to hand signs (done)
- **Phase 3: Voice and conversation**: text, push-to-talk or hands-free, answered out loud with lip-sync (done)
- **Phase 4: Perception**: she sees your face and body: presence, where you look, smiles, nods, shrugs, pointing; she smiles and nods back, and mirror mode lets your face drive hers (done)
- **Phase 5: Attention engine**: she decides what deserves a reaction, rests when you leave and greets you when you return, pauses when you look away, talks about what she sees, and her expressions follow what she is really doing (built, being tried)
- **Phase 6: Visual intelligence**: she knows the objects in view, which one you hold or point at, takes a close look when you ask about something, reads text you hold up, and looks at what she is talking about (built, being tried)
- **Phase 7: Memory**: she remembers the last half hour and, across days, what matters to you and what you talked about last time; "remember that..." saves something at once, and a Memory panel lets you see and delete everything (built, being tried)
- **Phase 8: Cognitive core**: a fast path for conversation and a slower one for hard questions, plus tools she uses with your permission
- **Phase 9: AR desk pet**: she stands on your desk in the camera feed, and you can poke or pat her

Phase 2 (mirror mode) was folded into Phase 4.

### Avatar customization

This folder holds headless Blender scripts that restyle the companion's VRM model into NOVA: a silver-white, techwear AI. The model's skeleton, lip-sync and VRM compatibility are kept intact throughout. Each step is a script that saves a new versioned file. The original model is never modified.

What has changed so far:
- Silver-white hair, cut to a chin-length bob
- Violet eyes with a cyan glint
- Black and pearl clothing with glowing cyan linework
- 17 expressions, including winks, smiles, brows and a blush
- A headset, a hair clip and a pendant
- Spring physics for hair and clothing
- A sleeker outline, with shorter sleeves and back panel

See [avatar-customization/CHANGELOG.md](avatar-customization/CHANGELOG.md) for each version and how it was verified. The phase plan is in [avatar-customization/docs/customization_plan.md](avatar-customization/docs/customization_plan.md).

## Quick start

To run the companion app you need Python 3.12, [uv](https://docs.astral.sh/uv/) and Node 18+.

```bash
# Terminal 1: backend
cd companion/backend
uv sync
uv run python scripts/download_model.py   # MediaPipe gesture, face and body models, about 18 MB
uv run uvicorn main:app --reload --port 8000

# Terminal 2: frontend
cd companion/frontend
npm install
npm run dev
```

Open http://localhost:5173, then allow camera access when macOS asks.

To talk with her, also install [Ollama](https://ollama.com) and download the models (all local, about 5 GB in total):

```bash
ollama pull qwen3.5:4b                        # her chat model
cd companion/backend
uv run python scripts/download_voice.py       # her voice (Kokoro), about 340 MB
uv run python scripts/download_hearing.py     # speech recognition (Whisper), about 480 MB
```

Details for each are in [companion/README.md](companion/README.md).

## About character models

No 3D character models are included in this repo. VRM models usually come with licenses that restrict sharing, so `.vrm` files are gitignored. So are all the Blender files, textures and renders from the customization work.

To use the app, bring your own model:
- Make one for free in [VRoid Studio](https://vroid.com/en/studio), or download one whose license allows your use.
- Save it as `companion/frontend/public/models/character.vrm`, or load it with the "Choose a .vrm file" button in the app.

## Tech stack

- **Vision:** OpenCV, MediaPipe (Hands, Gesture Recognizer)
- **Backend:** Python 3.12, FastAPI, Uvicorn, WebSockets
- **Conversation:** Ollama (qwen3.5:4b by default), Kokoro text-to-speech (kokoro-onnx), faster-whisper speech recognition
- **Frontend:** React 18, TypeScript, Vite, Material UI, three.js, three-vrm
- **3D pipeline:** Blender (headless Python scripts), the VRM Add-on for Blender
- **Tests:** pytest (backend), Vitest and Testing Library (frontend)

## License

[MIT](LICENSE). The license covers the code in this repo. It does not cover any character model you use with it.

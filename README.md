# Computer Vision Python

This repo is a set of computer vision projects in Python. It started as simple webcam hand tracking. It is growing into an AI anime companion: a 3D character who sees you through your webcam and reacts in real time.

Everything runs locally and uses public open-source libraries. The main ones are OpenCV, MediaPipe, FastAPI, React and three.js.

## What's here

| Folder | What it is | Status |
|---|---|---|
| [`HandTracking/`](HandTracking/) | The original hand tracking scripts, built with OpenCV and MediaPipe | Done, kept as a reference |
| [`companion/`](companion/) | The anime companion app. It reacts to hand gestures through the webcam | Phase 1 working |
| [`avatar-customization/`](avatar-customization/) | Blender scripts that restyle the companion's 3D model | v9 done |

### HandTracking

These are small, heavily commented scripts that show how webcam hand tracking works:

- `HandTrackingMin.py` is the minimal version. It opens the webcam, finds hands with MediaPipe, draws the 21 landmarks on each one, and shows the frame rate.
- `HandTrackingModule.py` packages that into a reusable module.

The scripts open camera index `1`. If you see the wrong camera or a black window, change it to `0`.

### Companion

The companion is a 3D anime character in your browser. Show a hand sign to the webcam and she reacts:

- She waves back when you wave.
- She smiles and nods at a thumbs up.
- She winks at a peace sign.
- She blushes at the love sign.
- Her head and eyes follow your hand, and she blinks and breathes while idle.

How it works: a Python backend (FastAPI + MediaPipe) reads the camera and recognizes gestures. It streams them over a WebSocket to a React frontend, which draws the character with three.js and three-vrm.

Setup, running and troubleshooting are in [companion/README.md](companion/README.md).

The app is built in phases ([companion/ROADMAP.md](companion/ROADMAP.md)):

1. **Gesture companion**: reacts to hand signs (working now)
2. **Mirror mode**: your face and body drive hers
3. **Voice**: talk to her, and she answers with lip-sync
4. **Mood awareness**: she adapts to how you look
5. **AR desk pet**: she stands on your desk in the camera feed, and you can poke or pat her

### Avatar customization

This folder holds headless Blender scripts that restyle the companion's VRM model into a silver-white, techwear AI assistant. The model's skeleton, lip-sync and VRM compatibility are kept intact throughout. Each step is a script that saves a new versioned file. The original model is never modified.

What has changed so far:
- Silver-white hair, cut to a chin-length bob
- Violet eyes with a cyan glint
- Black and pearl clothing with glowing cyan linework
- 17 expressions, including winks, smiles, brows and a blush
- A headset, a hair clip and a pendant
- Spring physics for hair and clothing

See [avatar-customization/CHANGELOG.md](avatar-customization/CHANGELOG.md) for each version and how it was verified. The phase plan is in [avatar-customization/docs/customization_plan.md](avatar-customization/docs/customization_plan.md).

## Quick start

To run the companion app you need Python 3.12, [uv](https://docs.astral.sh/uv/) and Node 18+.

```bash
# Terminal 1: backend
cd companion/backend
uv sync
uv run python scripts/download_model.py   # MediaPipe gesture model, about 8 MB
uv run uvicorn main:app --reload --port 8000

# Terminal 2: frontend
cd companion/frontend
npm install
npm run dev
```

Open http://localhost:5173, then allow camera access when macOS asks.

## About character models

No 3D character models are included in this repo. VRM models usually come with licenses that restrict sharing, so `.vrm` files are gitignored. So are all the Blender files, textures and renders from the customization work.

To use the app, bring your own model:
- Make one for free in [VRoid Studio](https://vroid.com/en/studio), or download one whose license allows your use.
- Save it as `companion/frontend/public/models/character.vrm`, or load it with the "Choose a .vrm file" button in the app.

## Tech stack

- **Vision:** OpenCV, MediaPipe (Hands, Gesture Recognizer)
- **Backend:** Python 3.12, FastAPI, Uvicorn, WebSockets
- **Frontend:** React 18, TypeScript, Vite, Material UI, three.js, three-vrm
- **3D pipeline:** Blender (headless Python scripts), the VRM Add-on for Blender
- **Tests:** pytest (backend), Vitest and Testing Library (frontend)

## License

[MIT](LICENSE). The license covers the code in this repo. It does not cover any character model you use with it.

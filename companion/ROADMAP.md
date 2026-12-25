# Roadmap

Each phase builds on the one before it. The end goal is a talking assistant that reads your
mood, plus an AR desk pet you can touch with your hand.

## Phase 1: Gesture companion (current)

She reacts to hand signs and follows your hand with her eyes.

- [x] Camera thread with MediaPipe Gesture Recognizer (Tasks API)
- [x] Wave detection, gesture smoothing, finger counting
- [x] WebSocket stream + MJPEG camera preview
- [x] VRM character with idle motion, blinking, eye contact and 8 reactions
- [ ] Tune reaction poses against your own character model

## Phase 2: Mirror mode

Your face and body drive hers.

- MediaPipe Face Landmarker: its blendshape scores (`eyeBlinkLeft`, `jawOpen`, `mouthSmileLeft`...)
  map onto the VRM expressions (`blink`, `aa`, `happy`...). It also gives head rotation.
- MediaPipe Pose Landmarker: shoulder, elbow and wrist positions -> arm bone rotations.
- A toggle between "companion" (Phase 1 reactions) and "mirror" modes.
- Backend: add the new tasks alongside the gesture recognizer in `vision/`. They all share the camera thread.

## Phase 3: Voice

You talk to her and she talks back.

- Speech-to-text (local Whisper-family model, or the browser's speech recognition).
- AI chat model with a character personality written as a system prompt.
- Text-to-speech for her voice.
- Lip-sync: drive the `aa` / `ih` / `ou` / `ee` / `oh` mouth shapes from the audio.
- Needs network calls to the chat model's API (and possibly cloud TTS). API keys go in
  environment variables, never in code.

## Phase 4: Mood awareness

She adjusts to how you look.

- Estimate your mood (happy, frustrated, tired...) from the Phase 2 face blendshapes.
- Pass the mood to the chat model so replies adapt ("you look frustrated" -> gentler, shorter answers).
- Her own expression responds to yours.

## Phase 5: AR desk pet

She stands on your desk in the live camera feed and reacts when you touch her.

- Show the camera feed as the scene background (the `/api/video` stream from Phase 1 is a starting point).
- Place her in the scene, scaled small.
- Map your hand landmarks into 3D and check for contact with her head and body: poke vs. pat.

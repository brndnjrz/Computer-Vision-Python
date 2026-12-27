# Roadmap

Each phase builds on the one before it. The end goal is NOVA (Neural Omniscience & Virtual
Ascension): a digital intelligence you can talk with, who reads your mood, plus an AR desk pet you
can touch with your hand.

## Phase 1: Gesture companion (done)

She reacts to hand signs and follows your hand with her eyes.

- [x] Camera thread with MediaPipe Gesture Recognizer (Tasks API)
- [x] Wave detection, gesture smoothing, finger counting
- [x] WebSocket stream + MJPEG camera preview
- [x] VRM character with idle motion, blinking, eye contact and 8 reactions
- [x] Tune reaction poses against your own character model (checked on the restyled model with
  `frontend/scripts/pose-sheet.ts`)
- [x] Liveliness pass (`frontend/src/character/liveliness.ts`): natural blinks (fast close, slower
  open, irregular gaps, occasional double blinks, fewer while watching your hand), eye darts and
  brief glances away, drifting idle motion, idle actions (head tilts, a sigh, a weight shift), a
  resting smile, expressions that fade out slower than they come on, and reactions that vary a
  little each time with the head leading the body

## Phase 2: Mirror mode

Your face and body drive hers.

- MediaPipe Face Landmarker: its blendshape scores (`eyeBlinkLeft`, `jawOpen`, `mouthSmileLeft`...)
  map onto the VRM expressions (`blink`, `aa`, `happy`...). It also gives head rotation.
- MediaPipe Pose Landmarker: shoulder, elbow and wrist positions -> arm bone rotations.
- A toggle between "companion" (Phase 1 reactions) and "mirror" modes.
- Backend: add the new tasks alongside the gesture recognizer in `vision/`. They all share the camera thread.

## Phase 3: Voice

You talk to her and she talks back. Everything runs on your Mac: the chat model through
[Ollama](https://ollama.com) (`llama3.2` to start), speech-to-text with faster-whisper and her
voice with Kokoro. Nothing leaves the machine once the models are downloaded. The chat model sits
behind one small interface (`backend/chat/brain.py`), so swapping it is a setting.

### Phase 3a: Text chat with her brain (done)
- [x] Backend talks to Ollama and streams the reply, split into sentences as they arrive.
- [x] Personality in a system prompt; each sentence starts with an emotion tag such as `[Amused]`.
      Missing or unknown tags fall back to a neutral face instead of breaking anything.
- [x] Chat panel in the app. Her face changes sentence by sentence; while the model is writing she
      glances up and to the side with the Thinking face.
- Done when: you type a message and her first sentence appears within about a second, with a matching face.

### Phase 3b: Her voice (done)
- [x] Kokoro speaks each sentence as soon as it is complete, while the rest is still being written.
- [x] Simple lip-sync: her mouth (`aa`) opens with the loudness of the audio.
- [x] Speaking state: each sentence's face starts with its audio; small nods on stressed words.
- [x] Voice switch in the Chat panel; text-only fallback when the voice isn't installed or fails.
- Done when: she says her replies out loud, her mouth moves, and speech starts within about 1.5 s.

### Phase 3c: Your voice (push-to-talk) (done)
- [x] Hold the mic button or Space to talk. faster-whisper turns it into text, which goes into the same chat.
- [x] Listening state: eye contact, the Listening face, a slight lean in, the occasional nod.
- [x] Pressing while she is still talking stops her. Quick taps, blocked microphones and silent
      recordings each get a clear message instead of a stray reply.
- Done when: you hold the key, speak, let go, and she answers out loud.

### Phase 3d: Hands-free conversation (done)
- [x] Voice activity detection, so she notices when you start and stop talking. It learns the room's
      background noise, and how much of her own voice the microphone picks up.
- [x] Interrupting: if you talk while she speaks, she stops and listens. Her history keeps only what
      you heard, marked as cut off.
- [x] Memory of the conversation so far, beyond the last few turns: older messages become notes.
- Done when: a back-and-forth works without touching the keyboard.
  (Code and tests are in; this still needs checking with a real microphone in the running app.)

### Phase 3e: Polish (current)
- [x] Lip-sync that picks `aa` / `ih` / `ou` / `ee` / `oh` per sound (learned from her voice at startup).
- [x] Nods timed to stressed words: found ahead in each sentence's vowel track, so the nod lands on the word.
- [x] Latency tuning: `backend/scripts/measure_latency.py` times each stage. Her voice now starts on
      the first clause of a long first sentence; median gap 2.8 s -> 1.8 s, worst 5.7 s -> 2.4 s.
- [x] Body language: a relaxed, asymmetric resting stance (soft elbows, a hand at her waist, curled
      fingers), slower breathing through chest and shoulders, weight shifts every 8-15 s, hand fidgets,
      a hand-on-hip idle and a hand to her chin while thinking.
- [x] Gesture reactions as layered, phased movements (notice, raise, hold, settle) with real finger
      shapes, mirroring your hand, a one-eyed wink, and a high five that waits for you.
- [ ] Try a 7-8B chat model (`ollama pull qwen2.5:7b` or `llama3.1:8b`, then compare with the
      latency script).
- Done when: a 5-minute conversation feels natural.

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

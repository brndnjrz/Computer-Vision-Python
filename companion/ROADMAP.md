# Roadmap

The goal is **NOVA** (Neural Omniscience & Virtual Ascension): a digital intelligence evolving toward
superintelligence, not an assistant that runs errands. She should understand what is happening
around her, remember what matters, decide what deserves her attention, and show what she is doing
through her body and face. Everything runs locally on the Mac.

Each phase builds on the one before it. Phases 1 and 3 keep their original numbers so older
commits and pull requests still make sense. The old Phase 2 (mirror mode) and Phase 4 (mood
awareness) are folded into the new Phases 4 and 5.

## How NOVA is put together

She is a set of separate systems, so one can be improved or swapped without rebuilding the rest:

| System | What it does | Where it lives |
|---|---|---|
| Perception | Camera, hands, face, body, objects | `backend/vision/` |
| Hearing and voice | Speech detection, speech to text, her voice, interruptions | `backend/voice/`, `frontend/src/voice/` |
| Cognitive core | Language, reasoning, deciding what to say | `backend/chat/` (Ollama) |
| Memory | The conversation, recent events, things you've told her | `backend/chat/session.py`, later SQLite |
| Attention (Phase 5) | Decides what deserves a reaction, and which reaction wins | new |
| Expression | Body, face, gaze, lip-sync | `frontend/src/character/` |
| Actions (Phase 8) | Tools she may use, with your permission | new |

Rules that hold across every phase:

- **The chat model stays out of the animation loop.** Perception and animation run every frame;
  the language model only decides what she says and the emotion of each sentence.
- **Her behavior reflects real events.** When she looks like she is thinking, listening or
  looking at something, it is because that is actually happening, not a random timer.
- **Cues, not conclusions.** A frown might mean concentration, not frustration. She reacts to what
  she can see without claiming to know how you feel.
- **Private by default.** Camera frames are never recorded or stored. Heavier analysis of a frame
  happens only when you ask. Screen sharing and tools need your explicit choice each time.
- **Fast first.** A median of about 1.8 s from you finishing to her speaking is the bar. A bigger
  model has to be clearly better to be worth being slower.

## Phase 1: Gesture companion (done)

She reacts to hand signs and follows your hand with her eyes.

- [x] Camera thread with MediaPipe Gesture Recognizer (Tasks API)
- [x] Wave detection, gesture smoothing (held 0.3 s, fires once until released), finger counting
- [x] WebSocket stream + MJPEG camera preview
- [x] VRM character with idle motion, blinking, eye contact and 8 reactions
- [x] Poses checked against the restyled model with `frontend/scripts/pose-sheet.ts`
- [x] Liveliness: natural blinks, eye darts, glances away, drifting idle motion, idle actions, a
  resting smile, expressions that fade out slower than they come on, reactions that vary each time

## Phase 2: Mirror mode (folded into Phase 4)

Face and body tracking now come first as Phase 4 (perception). Mirror mode, where your face and
body drive hers, becomes an optional toggle there.

## Phase 3: Voice and conversation (done)

You talk with her and she talks back: the chat model through [Ollama](https://ollama.com),
speech-to-text with faster-whisper, her voice with Kokoro.

### Phase 3a: Text chat (done)
- [x] Replies stream from Ollama, split into sentences, each tagged with an emotion.
- [x] Chat panel; her face changes sentence by sentence.

### Phase 3b: Her voice (done)
- [x] Kokoro speaks each sentence as soon as it is complete.
- [x] Text-only fallback when the voice isn't installed or fails.

### Phase 3c: Push-to-talk (done)
- [x] Hold the mic button or Space to talk; Listening state with eye contact and nods.

### Phase 3d: Hands-free conversation (done)
- [x] Voice activity detection that learns the room's noise and how much of her own voice the
      microphone picks up.
- [x] Interrupting her by talking; she keeps only what you heard.
- [x] Conversation memory beyond the last few turns, as notes.

### Phase 3e: Polish (done)
- [x] Lip-sync per vowel, learned from her voice.
- [x] Nods timed to stressed words.
- [x] Latency: her voice starts on the first clause of a long reply (median 2.8 s -> 1.8 s).
- [x] Body language: relaxed resting stance, breathing, weight shifts, hand fidgets, thinking pose.
- [x] Gesture reactions in phases (notice, raise, hold, settle) with finger shapes, mirroring,
      a wink and a high five that waits for you.
- [x] Identity: NOVA's personality prompt and name.
- [x] Thinking switched off for conversation (`think: false`; `OLLAMA_THINK=true` turns it on).
- [x] Choose her chat model: `qwen3.5:4b` is the default. Median gap before she speaks (M2 16 GB):
      `llama3.2` 1.8 s, `qwen3.5:4b` 3.1 s. Qwen 3.5 stays in character better, invents fewer
      details from the camera note (Phase 5) and can also read images (Phase 6). `qwen3.5:9b` is
      still worth a try later.
- Done when: a 5-minute conversation feels natural.

## Phase 4: Perception (face and body) (done)

She can see you, not just your hands. MediaPipe Face Landmarker (478 points, 52 expression scores,
head rotation) and Pose Landmarker run beside the gesture recognizer on the same camera thread.
These produce cues; Phase 5 decides what to do with them.

- [x] Presence: someone is there, has just arrived, or has left. Face and body together, so
      turning your head away is not leaving while your shoulders are still in view.
- [x] Head direction: facing her, looking away (after 1 s), coming back. Angles come from the eye
      corners and nose tip, which talking doesn't move, so speech doesn't read as nodding.
- [x] Face cues: smile, raised eyebrows, head tilt, nod, shake.
- [x] Upper-body cues: shrug, leaning in or back (from face size), crossed arms, which way you are
      pointing (up, down, left, right, or at her; sent with each hand, used from Phase 6).
- [x] Smoothing and a short per-person calibration: your neutral face, head angle and distance are
      learned in the first 2 s after you sit down, then follow slowly while you are calm.
- [x] First reactions: she smiles back, echoes a small head tilt, nods back, looks curious at
      raised brows, and looks at where your face is.
- [x] Mirror mode toggle: your expressions and head drive hers directly.
- [x] Face and body are optional: without their models (or with `FACE_ENABLED=false` /
      `BODY_ENABLED=false`) hands work as before.
- [x] Tried with the real camera (thresholds live in `backend/vision/face.py` and `body.py`).
- Done when: she reliably notices you sit down, look away and come back, and answers a smile.

## Phase 5: Attention engine (built, being tried)

What makes her feel aware: knowing *when* to notice something, *what* matters, and *how* to react.

- [x] Scene state (`backend/scene.py`): who is there and for how long, where they are looking,
      expression and posture, hands, what she is doing, and recent events with times and
      confidence. Readable at `/api/scene`.
- [x] Priorities (`frontend/src/attention/AttentionEngine.ts`): a full reaction only when she is
      free, a face-only answer while she talks, listens or thinks; smaller answers to repeats;
      per-cue cooldowns and spacing; cues that would be odd mid-sentence are let pass.
- [x] Presence states: standby when you leave (she stops talking if she was), looking up and
      greeting you when you return, pausing after the current sentence when you look away.
- [x] Expression from real states: a glance up when recalling, a focused look when analyzing,
      a tilt when weighing an opinion, a tilt and raised brow on unsure sentences, a small smile
      and nod when something is solved (`backend/chat/thinking.py`).
- [x] The scene goes to the chat model with each message, as a note on that message. Each event is
      told once. Small models still invent details sometimes; `qwen3.5:4b` less than `llama3.2`.
- [x] Reactions without words are common; speaking without being asked stays rare (a welcome back
      after 10+ minutes away, at most every 30 minutes, `PROACTIVE_SPEECH=false` to turn off).
- [ ] Try it for a while and tune the timings.
- Done when: she reacts to the right things at the right moments and is never distracting.

## Phase 6: Visual intelligence (built, being tried)

She understands what is in front of her.

- [x] On-demand look: when you ask ("what am I holding?", "read this") or press the camera
      button, one clean camera frame goes with your message to a model that reads images.
      `qwen3.5:4b` does, so no second model is needed (`OLLAMA_VISION_MODEL` for chat models that
      can't). The frame is used for that reply only, never stored (`backend/chat/looking.py`).
- [x] Continuous object labels with MediaPipe Object Detector (EfficientDet-Lite0, Apache 2.0),
      tracked across frames so each object keeps an id (`backend/vision/objects.py`).
      Not Ultralytics YOLO: its AGPL license conflicts with this repo's MIT license.
- [x] Pointing and holding: the object along your index finger, and the one in your hand, are
      marked, so "that one" and "the one on the left" work (2D for now, depth later).
- [x] She looks toward the object being discussed, and the camera preview highlights it.
- [x] Reading text you hold up, through the vision model. In a test it read a label and its date
      exactly; a dedicated OCR library only if that falls short.
- [ ] Try it with real objects and the real camera, and tune the hold and point rules.
- Done when: you can hold something up, ask about it, and get a correct, spoken answer.

## Phase 7: Memory (built, being tried)

She remembers what happened and what matters to you.

- [x] Short-term: a 30-minute timeline in the scene state (arrivals, gestures, cues, things picked
      up, close looks), sent when you ask about the recent past, so "what did I just show you?" and
      "did I just wave?" have answers. Kept in RAM only.
- [x] Long-term: facts about you and a one-line summary per conversation, saved in SQLite
      (`backend/data/memory.sqlite3`) across restarts (`backend/memory/`).
      - "Remember that..." saves at once, pinned; she also picks facts up herself when the
        conversation goes quiet or you close the app.
      - A fact is dropped unless most of its meaningful words are yours (catches invented memories);
        a changed fact replaces the old one.
      - Each reply gets only the few memories that fit, plus last time's summary at the start.
- [x] You can see what she remembers and make her forget any of it (the Memory panel,
      `/api/memories`).
- [x] A profile in your own words (`backend/data/profile.md`, private), always in her mind, so she
      knows who you are and how you like to be talked to from the first hello.
- [x] Checked with `qwen3.5:4b`: from a test conversation it kept the job, the boss's name, the exam
      and the love of rainy days, left out what NOVA herself suggested, and the next day opened with
      "did your bakery shift go smoothly yesterday?"
- [ ] Use it for a few days and tune what she keeps and how often she brings things up.
- Done when: she recalls something from yesterday's conversation without being reminded.

## Phase 8: Cognitive core

Better thinking without losing her speed.

- [ ] Fast and slow paths: a quick model for conversation, a slower one (or the same model with
      thinking on) for hard questions and image analysis, with her expression showing which is
      running.
- [ ] Tools with permission: local actions she can take, always confirmed before anything that
      changes something.
- [ ] Screen awareness: a window or screenshot you choose to share, never captured automatically.
- [ ] Optional suggestions: she may bring something up on her own, off by default and rare.
- Done when: she handles a hard question well while everyday chat stays as fast as today.

## Phase 9: AR desk pet

She stands on your desk in the live camera feed and reacts when you touch her.

- [ ] Camera feed as the scene background (the `/api/video` stream is a starting point).
- [ ] Place her in the scene, scaled small.
- [ ] Map your hand landmarks into 3D and check for contact with her head and body: poke vs. pat.

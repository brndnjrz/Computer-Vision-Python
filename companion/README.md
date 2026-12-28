# Companion: NOVA

**NOVA** (Neural Omniscience & Virtual Ascension) is a digital intelligence evolving toward
superintelligence, shown as a 3D anime character on your screen. She is not an assistant that runs
errands or automates tasks: she is a mind of her own, curious about the world and about you. She
sees your face, body and hand gestures through your webcam, talks with you out loud, and moves like
someone who is actually there. Everything runs on your Mac; nothing leaves it once the models are downloaded.

This folder holds the app, built in phases (see [ROADMAP.md](ROADMAP.md)):

- **Gestures (Phase 1):** show a hand sign and she answers with her whole body. Wave and she waves
  back; make a peace sign and she makes one too, tilts her head and winks; hold up your palm and she
  holds hers up for a high five until you lower yours. Her eyes and head follow your hand.
- **Text chat (Phase 3a):** type to her in the Chat panel. A local AI model (through Ollama) writes
  her replies, and her face follows the emotion of each sentence.
- **Her voice (Phase 3b):** she says each sentence out loud with a local voice (Kokoro), and her lips
  form the vowels she is saying.
- **Push-to-talk (Phase 3c):** hold the mic button (or Space) and talk. A local Whisper model turns
  what you said into text, and she answers out loud.
- **Hands-free (Phase 3d):** turn on Hands-free and just talk. She notices when you start and stop,
  you can talk over her to interrupt, and she keeps notes so she remembers earlier parts of the
  conversation.
- **Polish (Phase 3e):** a relaxed, natural resting pose with breathing, weight shifts and
  small hand movements; gestures that play in phases with real finger shapes; nods that land on
  stressed words; and replies that start sooner.
- **Perception (Phase 4):** she sees you, not just your hands. She notices when you sit down, look
  away and look back; she smiles back, nods back, echoes a head tilt and looks at where your face
  is. Mirror mode lets your face and head drive hers.
- **Attention (Phase 5):** she decides what deserves a reaction. No waving in the middle of an
  answer, no reacting to the same thing over and over. She rests when you leave and greets you when
  you come back, pauses when you look away mid-reply, can talk about what she sees, and her thinking
  face follows what she is really doing (remembering, working something out, weighing an opinion).
- **Visual intelligence (Phase 6):** she knows the everyday objects in view and which one you hold
  or point at. Ask "what am I holding?" or "read this" and she takes a close look through the
  camera, reads labels and writing, and looks at the thing she is talking about.
- **Memory (Phase 7):** she remembers you from one day to the next: your name, the people in your
  life, your plans, and what you talked about last time. Say "remember that..." and she keeps it.
  A short private profile you write tells her who you are from the first hello. The Memory panel
  shows everything she remembers, and you can make her forget any of it.

## How it fits together

```
Webcam -> backend (Python)                          -> frontend (browser)
          OpenCV reads frames                          React + MUI panels
          MediaPipe finds hands + gestures   --WS-->   animation controller (Animator.ts):
          wave detection + gesture debouncing            idle      resting stance, breathing, weight shifts
          MediaPipe finds face + body        attention engine (AttentionEngine.ts) decides what
          cues: sat down, smile, nod, ...    gets a reaction, then:
          MediaPipe finds objects, held or               talk      listening, thinking, speaking
          pointed at; scene state (scene.py)             cue       smiling back, nodding back
Mic    -> Whisper (your words)                           gesture   arm + fingers, in phases
          Ollama (her reply, sentence by     --WS-->     face      emotions, wink, lip-sync
          sentence) -> Kokoro (her voice)                gaze      eyes and head, and the object
          a close look sends one camera                            she is talking about
          frame with the message                     three.js + three-vrm draws her
```

The chat model never drives the animation frame by frame: it only picks an emotion per sentence.
Gesture events, conversation state and her voice feed the animation controller, which blends the
layers every frame.

- **backend/**: FastAPI app. A background thread reads the camera, runs MediaPipe's Gesture
  Recognizer, and turns its per-frame guesses into clean events (`wave`, `thumbs_up`, ...).
  The same thread runs the Face Landmarker and Pose Landmarker when their models are present:
  `vision/face.py` reads head direction and expressions, `vision/body.py` shrugs and crossed arms,
  and `vision/perception.py` combines them with presence into cues (`arrived`, `smile`, `nod`, ...).
  `vision/objects.py` tracks everyday objects from MediaPipe's Object Detector and works out which
  one you hold or point at. `scene.py` keeps the scene state: who is there, where they look, the
  objects in view, and recent events with times and confidence. A short note from it goes to the chat model with each message, and it can be
  read at `/api/scene`.
  Results stream to the browser over the WebSocket at `/ws/vision`. A live camera preview
  with landmarks drawn on it is at `/api/video`.
- **backend/chat/**: chat with a local model. `brain.py` talks to Ollama, `persona.py` is her
  personality and emotion tags, `sentences.py` splits the streamed reply into tagged sentences.
  `looking.py` decides when a message needs a close look (one camera frame sent to the model) and
  which object it is about.
  Replies stream to the browser over the WebSocket at `/ws/chat`.
- **backend/memory/**: her long-term memory, in one SQLite file (`backend/data/memory.sqlite3`).
  `store.py` is the notebook, `asked.py` handles "remember that...", `review.py` is her own review
  of a conversation (facts and a one-line summary), `keeper.py` decides when that runs, and
  `recall.py` picks the few memories that go with each reply. `profile.py` reads your profile
  (`backend/data/profile.md`) and notices when you edit it. Listed and deleted at `/api/memories`.
- **backend/voice/**: speech. `stt.py` turns your recording into text with faster-whisper.
  `tts.py` turns each sentence of hers into a WAV with Kokoro, while the rest of the reply is
  still being written, and `visemes.py` works out which vowel her mouth should form at each moment.
- **frontend/**: Vite + React + TypeScript. `src/character/` holds the 3D code: `idle.ts` is her
  resting stance and breathing, `hands.ts` the finger shapes, `reactions.ts` her gesture
  reactions, `cues.ts` her answers to your face and body (and mirror mode), and `Animator.ts` layers them together each frame. `src/chat/` and
  `src/components/ChatPanel.tsx` are the chat. `src/voice/` records push-to-talk, listens for speech
  in hands-free mode, plays her voice in order and keeps each sentence's face in step with its audio.
  `src/attention/` is the attention engine: everything she notices goes through it first.
  `src/components/MemoryPanel.tsx` shows what she remembers; `src/api/memories.ts` talks to `/api/memories`.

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
uv run python scripts/download_model.py  # MediaPipe gesture, face, body and object models (~25 MB)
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
ollama pull qwen3.5:4b   # about 4 GB; run it again later to update the model
```

The Ollama app (or `ollama serve`) must be running while you chat. The default model is
`qwen3.5:4b`: it stays in character as NOVA and sticks to what the camera reports better than
smaller models. To use another one, pull it and start the backend with `OLLAMA_MODEL` set to it,
for example `llama3.2`, which answers about a second sooner but invents more:

```bash
ollama pull llama3.2
OLLAMA_MODEL=llama3.2 uv run uvicorn main:app --reload --port 8000
```

Models that can reason before they answer (Qwen 3.5, DeepSeek R1) have that turned off, because it
adds seconds to every reply. `OLLAMA_THINK=true` turns it on (only for models that support it).
Her name comes from `COMPANION_NAME` (default: `NOVA`; her
personality is in `backend/chat/persona.py`).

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

Other settings (`FRAME_WIDTH`, `FRAME_HEIGHT`, `MAX_HANDS`, `JPEG_QUALITY`, `MODEL_PATH`,
`FACE_ENABLED`, `BODY_ENABLED`, `BODY_EVERY_N_FRAMES`) work the same way. See `backend/settings.py`.

## Chatting with her

Type in the **Chat** panel and press Enter (Shift+Enter for a new line). While the model is writing
she thinks, and how depends on what you asked: asked to remember something, she glances up; asked
to work something out (why, how, a sum, a long message), she looks down with a focused face; asked
her opinion, she looks aside with her head tilted. Otherwise she looks up and to the side with her
Thinking face. If it takes a moment, she brings a hand to her chin. When a sentence of hers hedges
("I'm not sure", "maybe") she tilts her head with a curious brow; when she has just worked something
out, she starts with a small smile and a firmer nod. Then each sentence of her reply appears with
its own expression, and she nods as each one starts. If Ollama isn't running or the model isn't
downloaded, the panel says what to run; press **Check again** afterwards.

The first reply after starting Ollama is slower, because the model has to load into memory first.
After that it stays loaded for 30 minutes.

When her voice is set up, the **Voice** switch in the Chat panel is on. Each sentence then appears
when she starts saying it, her lips follow the sounds of her voice, and she gives a small nod on
stressed words (spotted ahead in the audio, so the nod lands on the word). When her first sentence is
long, her voice starts on its first clause while the model is still writing the rest, so she starts
talking sooner. Turn the switch off for text only. If the voice isn't installed the panel says what
to run, and she replies in text.

**Lip-sync:** her mouth forms the vowel she is saying (the model's five mouth shapes: `aa`, `ih`,
`ou`, `ee`, `oh`) and closes on pauses and consonants. The backend reads the vowels from her voice:
the first time it starts with a voice it has Kokoro say about 40 short words to learn how each vowel
sounds in that voice (about 15 s, in the background, saved to `backend/models/visemes-*.json`).
Until then her mouth just opens with loudness. While she talks, her emotion shows in her eyes, brows
and smile, and the mouth is left to the lip-sync.

**Talking to her:** hold the mic button next to Send, or hold Space when you're not typing in the
message box. While you hold it she stops talking, looks at you with her Listening face and nods now
and then. Let go and your words appear in the chat (after a moment of "Hearing you"), then she
answers. The microphone is only open while you hold the button.

**Hands-free:** turn on the **Hands-free** switch under the message box and just talk. The bar shows
how loud the microphone hears you; it turns green when that counts as speech. She waits for about
0.8 s of quiet before answering, so short pauses don't cut you off. To interrupt her, start talking
while she speaks: she stops, listens, and remembers only the part of her reply you heard.
Headphones work best. With laptop speakers she learns how much of her own voice the microphone
picks up so it can't interrupt her, but then you may need to speak up (or lower the volume) to cut
in. The microphone stays open while the switch is on.

**How quickly she answers:** `backend/scripts/measure_latency.py` times each stage with the real
models (hearing you, the model's first sentence, her voice). On an M2 (16 GB), the median gap is
about 1.8 s with `llama3.2` and 3.1 s with `qwen3.5:4b`, plus the 0.8 s of quiet hands-free waits
for. Compare any model with `--model`, e.g. `.venv/bin/python scripts/measure_latency.py --model qwen3.5:4b`.

**Within one conversation:** the last 12 messages go to the model word for word. Older ones are
folded into short notes (written by the model itself, between replies), so she keeps track of a long
conversation. Remembering you across days is the next section.

## Her memory

She remembers you from one conversation, and one day, to the next. Everything is kept in one file
on your Mac, `backend/data/memory.sqlite3`, which git ignores. Camera pictures are never kept, only
words.

- **Tell her who you are.** Write a short profile of yourself in `backend/data/profile.md`: who you
  are, what kind of person you are, how you like to be talked to. Start from the example:

  ```bash
  cd companion/backend && mkdir -p data && cp profile.example.md data/profile.md
  ```

  Plain sentences about yourself in the third person ("Their name is Alex."), like the example, so
  she reads them as being about you. Headings and `<!-- comments -->` are skipped. Keep it to a few
  hundred words: she reads it with every reply, and anything past 3,500 characters (about 550
  words) is cut, with a warning in the backend log. She has it in mind in every reply, so she knows
  you from the first hello, and she is told to bring up your work or private details only when they
  matter. It is private (git ignores `backend/data/`), edits apply on her next reply without a
  restart, and the Memory panel shows it under **Who you are**. It makes the first reply of a
  conversation about a second slower and later ones a few tenths of a second slower (measured with
  about 300 words, on an M2). It is used whether or not `MEMORY_ENABLED` is on.
- **Ask her to remember.** Start a message with "remember that..." (or "don't forget...", "keep in
  mind..."), typed or spoken: "remember that my sister's name is Ana". It is saved at once, worded
  about you ("Their sister's name is Ana."), and marked **You asked**. Saying it again updates it.
  Questions like "do you remember my name?" are just questions.
- **She notices things herself.** When the conversation has been quiet for 2 minutes, and when you
  close the app, she reads back what was said and writes down facts worth keeping: names, people and
  pets, plans with dates, work, likes. She only writes down what *you* said. As a check, a fact is
  thrown out unless most of its meaningful words are your own, which catches most of what a small
  model invents. A fact that changes ("I moved to Austin") replaces the old one. She also writes a
  one-line summary of each conversation.
- **She uses it.** With each message she gets the few memories that fit (the ones your message is
  about, your name, the ones you asked her to keep, recent ones), not the whole list. At the start
  of a conversation she also gets the summary of the last one, so she may ask how the exam went.
- **Dates are pinned down.** "My exam is on Thursday" is saved as "...on Thursday, December 31",
  and "tomorrow", "this weekend" or "next week" become real dates too (worked out in code, not by the
  model). Once a date has passed she is told so, and asks how it went instead of wishing you luck.
  "Every Thursday" and "on Mondays" are habits and stay as they are.
- **The last half hour.** Ask "did I just wave?" or "what did I show you a minute ago?" and she gets
  a short timeline of the last 30 minutes: arrivals, gestures, smiles and nods, things you picked up
  and what you showed her up close. This part is never saved.
- **The Memory panel** in the sidebar shows your profile under **Who you are** (Show to read it
  all) and lists everything she remembers, under **About you** and **Past conversations**, with
  dates. The x next to an entry makes her forget it; **Forget
  everything** wipes it all (after asking).

Settings: `MEMORY_ENABLED=false` turns long-term memory off (she forgets everything when the app
closes, as before Phase 7). `MEMORY_REVIEW_AFTER_S` (default 120) is how long the conversation must
be quiet before she reviews it. `MEMORY_PATH` moves the file, and `PROFILE_PATH` moves your
profile.

With `qwen3.5:4b` a review takes about 4 to 5 seconds and runs in the background, so it never slows
a reply. If you talk while it runs, it stops and tries again at the next quiet spell.

## Viewing her

Use the **Face / Upper body / Full body** buttons at the bottom-left. The camera fits itself to your
model's skeleton, so tall and short models both stay in frame. Drag to rotate, scroll to zoom,
right-drag to pan. Click the selected framing button again to snap back. **Hide panel** gives her
the whole window.

## Gestures

| Gesture | She... |
|---|---|
| Wave (open hand, side to side) | raises her hand and waves back, smiling |
| Thumbs up | gives you a thumbs up with a smile and a nod |
| Thumbs down | lowers her head, disappointed |
| Peace sign | makes a peace sign beside her face, tilts her head and winks |
| Fist | startles a little: eyes wide, both fists up to her chest |
| Point up | looks up, raises a finger ("oh!") and looks back at you |
| "I love you" sign (thumb, index and pinky up; middle and ring folded) | makes the same sign with a warm smile |
| Open palm, held still | raises her palm for a high five and holds it while yours stays up (up to about 5 s) |

She mirrors you: a hand on the right of the camera view is answered with her left hand. Each
reaction moves only the arm it needs, in phases (she notices, raises her arm, does the gesture,
settles back), while the rest of her keeps breathing. When nothing is happening she stands relaxed,
shifts her weight every so often, adjusts a hand, or rests a hand on her hip for a while.

A gesture has to be held for about a third of a second to count, so brief flickers are
ignored. The open palm needs a bit longer and must be still, so a wave doesn't trigger it.

## She sees you

With the face and body models downloaded, she reads more than your hands. The Vision panel says
what she sees right now ("Face: looking at her, smiling") and lists what she noticed.

| You... | She notices | She... |
|---|---|---|
| sit down in front of the camera | You sat down | lifts her head a little and smiles, eyes on you |
| look away for a second or more, then back | You looked away / You looked back | smiles softly when you come back |
| smile | You smiled | smiles back, a moment later |
| nod | Nod | nods back twice |
| raise your eyebrows | Eyebrows up | looks curious and tilts her head |
| shake your head | Head shake | looks a little unsure |
| shrug | Shrug | gives a small amused tilt |
| lean in toward the screen | Leaned in | leans in a touch and gives you her attention |
| tilt your head | Head tilt | tilts hers the same way, a little, while yours stays tilted |
| leave | You left | stops talking if she was, and rests until you are back (see below) |
| lean back, cross your arms | Leaned back / Arms crossed | notices, without reacting (it shows in the Vision panel and she can mention it) |

Her eyes and head also follow where your face is, so she looks at you rather than straight ahead.
Your hand still wins when it is in view.

**The first two seconds after you sit down** she learns your neutral face and normal distance, so
a resting smile or an off-center camera isn't mistaken for a cue. She reacts to nothing during
that time. The panel says "learning your face..." and the camera preview labels it too. Your
neutral keeps adjusting slowly while you sit calmly, so a change of posture becomes the new normal
after half a minute or so.

**Turning your head far away** can make the face model lose you. If the body model still sees your
shoulders, that counts as looking away, not leaving. You count as gone after about 2.5 seconds
with neither.

**Mirror mode:** switch on **Mirror me** in the Vision panel (it appears once face tracking is
ready). Your expressions and head now drive hers like a mirror: smile and she smiles, open your
mouth and hers opens, blink and she blinks with the eye on the same side of the screen. Her arms
keep idling and still answer gestures. Her normal expressions come back when your face leaves the
frame or you switch it off.

**Turning them off:** each model only runs when its file is there. `FACE_ENABLED=false` or
`BODY_ENABLED=false` switches one off to save CPU. The body model runs on every second frame
(`BODY_EVERY_N_FRAMES=2`) because body cues are slow. If a model is missing, hands keep working and
the panel shows how to download it; downloading while the app runs turns it on within a few seconds.

## Showing her things

With the object model downloaded (`uv run python scripts/download_model.py`, about 7 MB more), she
knows what is in front of the camera: everyday things like a cup, a bottle, a phone, a book, a
laptop, scissors or an apple (the 80 labels of the COCO dataset). The camera preview draws a box
around each one, and the Vision panel lists them: "Objects: cup (in your right hand), book (pointed
at)". People are left out; face, body and hands cover you.

- **Holding.** A thing counts as held when your palm or two fingertips are on it.
- **Pointing.** Point with your index finger and the object nearest the line of your finger is
  the one you mean. Pointing at the camera doesn't pick anything.
- **Left and right are yours.** "The one on the left" means your left, as in the mirrored preview.

**Asking about something.** Ask "what am I holding?", "what is this?", "read this", "what does it
say?", "what colour is my mug?" or "how many fingers am I holding up?", typed or spoken. She then
takes a close look: one camera frame goes to the chat model with your message, the chat bubble says
**Taking a look**, and she answers from the picture. It is the real camera image (not mirrored, so
writing reads the right way), without the preview's drawings, and it is only used for that one
reply. It is never saved or added to the conversation history. A close look takes a few seconds
longer than a normal reply (about 4 s to the first word on an M2).

The camera button next to the message box asks for a close look with your next message, whatever
you say. It switches itself off after that message.

**She looks at it.** When her reply is about one object (the one you point at, then the one you
hold, then one you name, like "the cup" or "the one on the right"), her eyes and head turn toward
it for a few seconds and the camera preview gives it a thicker outline.

**Which model reads the picture.** `qwen3.5:4b`, the default chat model, reads images, so nothing
else is needed. With a chat model that can't (`llama3.2`), set a second one for close looks:

```bash
OLLAMA_MODEL=llama3.2 OLLAMA_VISION_MODEL=qwen3.5:4b uv run uvicorn main:app --reload --port 8000
```

Without one, she says she can't take a close look. `LOOK_ENABLED=false` turns close looks off,
`OBJECTS_ENABLED=false` turns the object labels off. The detector runs on every fifth frame
(`OBJECTS_EVERY_N_FRAMES=5`) and ignores guesses below 40% (`OBJECT_MIN_SCORE=0.4`).

**Limits.** The object labels are a quick guess from a small model: it misses things that aren't in
its 80 labels, and gets some wrong (a remote can read as a phone). The close look is far better,
and is what she uses when you ask. Small print far from the camera may be unreadable at the
camera's 640x480; hold it closer.

## Her attention

Everything she notices (your gestures, your face and body, you arriving or leaving) goes through
the attention engine first (`frontend/src/attention/AttentionEngine.ts`). It decides whether she
reacts, and how much. The Vision panel shows her state (**With you**, **Resting: nobody there**,
**Waiting for you to look back**) and what she decided about the last few things, with the reason.

- **Busy means smaller.** While she is talking, listening or thinking, a gesture gets a face-and-head
  answer instead of her arm: a wave gets a smile, a thumbs up a nod. Her arm only moves when she is free.
- **No repeats.** The same gesture again within 8 seconds gets a smaller answer, and a third time
  none. Each face cue has its own cooldown (smile 8 s, nod 4 s...), and two responses are always at
  least 2.5 s apart.
- **Nothing odd mid-sentence.** She doesn't nod back while she is talking, or react to a shrug or a
  raised brow in the middle of her own sentence. Smiling back is always fine.
- **Standby.** With face or body tracking on, she rests while nobody is there: calm face, eyes low,
  still glancing around now and then. If you leave while she is talking, she stops, and she keeps
  only what you heard.
- **Greeting.** When you sit down she looks up and smiles, with a wave if you were gone for a
  while. Back within 15 seconds is just a "there you are".
- **Pausing for you.** If you look away while she is talking, she finishes the sentence and waits.
  She carries on when you look back, or after 4 seconds anyway.
- **Speaking without being asked stays rare.** If you come back after 10 minutes or more, she may
  welcome you back out loud, at most once every 30 minutes. `PROACTIVE_SPEECH=false` turns that off;
  `GREET_AFTER_AWAY_S` and `GREET_MIN_GAP_S` change the timing.

**She can talk about what she sees.** With each message, the chat model gets a short camera note:
whether you are there and for how long, whether you are looking at her, smiling, leaning in, what
your hands show, and anything new since your last message (a wave, a nod). Each event is told only
once, so she doesn't bring up the same wave on every reply. The note is told it is everything the
camera says, but small models still add details now and then ("you're leaning forward"):
`qwen3.5:4b` does that less often than `llama3.2`. Open http://localhost:8000/api/scene to see the
scene state and the exact note.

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

Mirror mode drives her face from yours, which also needs those expressions (and `blinkLeft` /
`blinkRight`) to exist.

## Tests

```bash
cd companion/backend && uv run pytest
cd companion/frontend && npm test && npm run typecheck
```

## Tuning the poses

The poses are hand-written numbers, checked against the restyled model, and every model is a
little different. If an arm goes through her body or a palm faces the wrong way, edit
`frontend/src/character/reactions.ts` (gestures), `idle.ts` (resting stance) or `hands.ts`
(fingers). `frontend/src/character/pose.ts` explains which way each axis turns. Vite reloads the
page when you save.

To check a pose without the app, render it to a picture (no browser needed; flat grey-green
shading, no textures, which is enough to spot clipping):

```bash
cd companion/frontend
npx vite-node scripts/pose-sheet.ts -- /tmp/peace.png peace --times 0.3,0.6,1.2,2 --yaw 0,60
```

Each time is a snapshot that many seconds after the gesture starts; `--yaw` adds camera angles
around her. `idle` and `thinking` work in place of a gesture name, and `--try pose.json` tries bone
numbers before you put them in the code.

import { Box, Button, CssBaseline, Stack, ThemeProvider } from '@mui/material';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { EMPHASIS_LEAD_S } from './character/Animator';
import type { CharacterStage } from './character/CharacterStage';
import { useChatSocket } from './chat/useChatSocket';
import type { ModelInfo } from './character/expressions';
import { CharacterView } from './components/CharacterView';
import { ChatPanel } from './components/ChatPanel';
import { ExpressionPanel } from './components/ExpressionPanel';
import { GestureLegend } from './components/GestureLegend';
import { VisionPanel } from './components/VisionPanel';
import { theme } from './theme';
import { MicRecorder, type Recording } from './voice/MicRecorder';
import { MicStream } from './voice/MicStream';
import { ReplyVoice } from './voice/ReplyVoice';
import { useHandsFree } from './voice/useHandsFree';
import { usePushToTalk } from './voice/usePushToTalk';
import { VoicePlayer } from './voice/VoicePlayer';
import type { CueEvent, GestureEvent, VisionUpdate } from './vision/types';
import { useVisionSocket } from './vision/useVisionSocket';

const SIDEBAR_WIDTH = 360;

export function App() {
  const stageRef = useRef<CharacterStage | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  // These run for every camera frame, so they talk to the 3D stage directly instead of via React state.
  const handleUpdate = useCallback((update: VisionUpdate) => {
    stageRef.current?.setAttention(update.hands[0]?.palm ?? null);
    stageRef.current?.setHandHeld(update.hands.some((hand) => hand.gesture === 'open_palm'));
    stageRef.current?.setFace(update.face ?? null);
  }, []);
  const handleCue = useCallback((cue: CueEvent) => {
    stageRef.current?.notice(cue.name);
  }, []);
  const handleEvent = useCallback((event: GestureEvent) => {
    stageRef.current?.triggerReaction(event.name);
  }, []);
  const handlePreview = useCallback((name: string) => {
    stageRef.current?.previewExpression(name);
  }, []);

  const vision = useVisionSocket({ onUpdate: handleUpdate, onEvent: handleEvent, onCue: handleCue });
  const [mirrorOn, setMirrorOn] = useState(false);
  useEffect(() => {
    stageRef.current?.setMirror(mirrorOn);
  }, [mirrorOn, modelInfo]);

  // Her voice: one player for the app, and a coordinator that times her face to the audio.
  const player = useMemo(() => new VoicePlayer(), []);
  const replyVoice = useMemo(
    () => new ReplyVoice({ say: (text, emotion, duration) => stageRef.current?.say(text, emotion, duration) }, player),
    [player],
  );
  const [voiceOn, setVoiceOn] = useState(true);
  const handleModelLoaded = useCallback(
    (info: ModelInfo | null) => {
      setModelInfo(info);
      stageRef.current?.setVoiceLevel(() => player.level());
      stageRef.current?.setVoiceShape(() => player.shape());
      stageRef.current?.setVoiceStress(() => player.takeStress(EMPHASIS_LEAD_S));
    },
    [player],
  );

  const chat = useChatSocket({
    onThinking: () => stageRef.current?.setThinking(true),
    onSentence: (index, text, emotion) => replyVoice.sentence(index, text, emotion),
    onAudio: (index, wav, _duration, mouth) => replyVoice.audio(index, wav, mouth),
    onVoiceError: () => replyVoice.voiceFailed(),
    // A finished reply keeps playing its queued sentences; only a failed one stops her thinking.
    onReplyEnd: () => stageRef.current?.setThinking(false),
    onDisconnect: () => {
      replyVoice.stop();
      stageRef.current?.stopSpeaking();
    },
  });
  const voiceReady = chat.chat.voice?.state === 'ready';
  const { send, sendRecording, interrupt } = chat;
  const handleSend = useCallback(
    (text: string) => {
      const speak = voiceOn && voiceReady;
      // Sending is a click or key press, which is when browsers allow sound to start.
      if (speak) player.unlock();
      replyVoice.begin(speak);
      send(text, speak);
    },
    [voiceOn, voiceReady, player, replyVoice, send],
  );

  // Push-to-talk: hold to talk, let go to send. She stops talking and listens while you hold.
  const recorder = useMemo(() => new MicRecorder(), []);
  const canTalk =
    chat.connection === 'open' &&
    chat.chat.status?.state === 'ready' &&
    chat.chat.hearing?.state === 'ready' &&
    !chat.chat.busy;
  const [handsFreeOn, setHandsFreeOn] = useState(false);
  const talk = usePushToTalk({
    recorder,
    enabled: canTalk && !handsFreeOn,
    onStart: () => {
      player.unlock(); // pressing is a user gesture, so her reply's audio may play later
      replyVoice.stop();
      stageRef.current?.stopSpeaking();
      stageRef.current?.setListening(true);
    },
    onRecording: (recording: Recording) => {
      stageRef.current?.setListening(false);
      const speak = voiceOn && voiceReady;
      replyVoice.begin(speak);
      sendRecording(recording.base64, recording.mime, speak);
    },
    onCancel: () => stageRef.current?.setListening(false),
  });

  // Hands-free: the microphone stays open and she notices when you start and stop talking.
  const mic = useMemo(() => new MicStream(), []);
  const handsFreeReady =
    chat.connection === 'open' && chat.chat.status?.state === 'ready' && chat.chat.hearing?.state === 'ready';
  const handsFree = useHandsFree({
    mic,
    enabled: handsFreeOn && handsFreeReady,
    herLevel: () => player.level(),
    onSpeechStart: () => {
      // Talking over her stops her. The backend keeps only what you heard of her reply.
      if (replyVoice.speaking()) {
        interrupt(replyVoice.spoken());
        replyVoice.stop();
      }
      stageRef.current?.setListening(true);
    },
    onUtterance: (recording: Recording) => {
      stageRef.current?.setListening(false);
      const speak = voiceOn && voiceReady;
      replyVoice.begin(speak);
      sendRecording(recording.base64, recording.mime, speak, true);
    },
    onDiscard: () => stageRef.current?.setListening(false),
  });
  const handleHandsFreeChange = useCallback(
    (on: boolean) => {
      // The switch is a click, which lets her replies play sound later.
      if (on) player.unlock();
      setHandsFreeOn(on);
    },
    [player],
  );

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Box
        sx={{
          position: 'fixed',
          inset: 0,
          display: 'flex',
          background: 'linear-gradient(180deg, #1d1b2f 0%, #3b2f4f 100%)',
        }}
      >
        {/* The character gets its own area, so the panels never cover her. */}
        <Box sx={{ position: 'relative', flex: 1, minWidth: 0 }}>
          <CharacterView stageRef={stageRef} onModelLoaded={handleModelLoaded} />
          <Button
            size="small"
            variant="outlined"
            sx={{ position: 'absolute', top: 16, right: 16 }}
            onClick={() => setSidebarOpen((open) => !open)}
          >
            {sidebarOpen ? 'Hide panel' : 'Show panel'}
          </Button>
        </Box>

        {sidebarOpen && (
          <Stack
            component="aside"
            spacing={2}
            sx={{ width: SIDEBAR_WIDTH, flexShrink: 0, p: 2, overflowY: 'auto', borderLeft: 1, borderColor: 'divider' }}
          >
            <ChatPanel
              connection={chat.connection}
              chat={chat.chat}
              onSend={handleSend}
              onRecheck={chat.recheck}
              voiceOn={voiceOn}
              onVoiceChange={setVoiceOn}
              talk={talk}
              onTalkPress={talk.press}
              onTalkRelease={talk.release}
              handsFree={{ on: handsFreeOn, ...handsFree }}
              onHandsFreeChange={handleHandsFreeChange}
            />
            <VisionPanel
              connection={vision.connection}
              latest={vision.latest}
              recentEvents={vision.recentEvents}
              recentCues={vision.recentCues}
              mirrorOn={mirrorOn}
              onMirrorChange={setMirrorOn}
            />
            <ExpressionPanel info={modelInfo} onPreview={handlePreview} />
            <GestureLegend />
          </Stack>
        )}
      </Box>
    </ThemeProvider>
  );
}

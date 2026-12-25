import { Box, Button, CssBaseline, Stack, ThemeProvider } from '@mui/material';
import { useCallback, useMemo, useRef, useState } from 'react';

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
import { ReplyVoice } from './voice/ReplyVoice';
import { usePushToTalk } from './voice/usePushToTalk';
import { VoicePlayer } from './voice/VoicePlayer';
import type { GestureEvent, VisionUpdate } from './vision/types';
import { useVisionSocket } from './vision/useVisionSocket';

const SIDEBAR_WIDTH = 360;

export function App() {
  const stageRef = useRef<CharacterStage | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  // These run for every camera frame, so they talk to the 3D stage directly instead of via React state.
  const handleUpdate = useCallback((update: VisionUpdate) => {
    stageRef.current?.setAttention(update.hands[0]?.palm ?? null);
  }, []);
  const handleEvent = useCallback((event: GestureEvent) => {
    stageRef.current?.triggerReaction(event.name);
  }, []);
  const handlePreview = useCallback((name: string) => {
    stageRef.current?.previewExpression(name);
  }, []);

  const vision = useVisionSocket({ onUpdate: handleUpdate, onEvent: handleEvent });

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
    },
    [player],
  );

  const chat = useChatSocket({
    onThinking: () => stageRef.current?.setThinking(true),
    onSentence: (index, text, emotion) => replyVoice.sentence(index, text, emotion),
    onAudio: (index, wav) => replyVoice.audio(index, wav),
    onVoiceError: () => replyVoice.voiceFailed(),
    // A finished reply keeps playing its queued sentences; only a failed one stops her thinking.
    onReplyEnd: () => stageRef.current?.setThinking(false),
    onDisconnect: () => {
      replyVoice.stop();
      stageRef.current?.stopSpeaking();
    },
  });
  const voiceReady = chat.chat.voice?.state === 'ready';
  const { send, sendRecording } = chat;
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
  const talk = usePushToTalk({
    recorder,
    enabled: canTalk,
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
            />
            <VisionPanel connection={vision.connection} latest={vision.latest} recentEvents={vision.recentEvents} />
            <ExpressionPanel info={modelInfo} onPreview={handlePreview} />
            <GestureLegend />
          </Stack>
        )}
      </Box>
    </ThemeProvider>
  );
}

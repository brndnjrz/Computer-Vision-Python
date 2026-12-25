import { Box, Button, CssBaseline, Stack, ThemeProvider } from '@mui/material';
import { useCallback, useRef, useState } from 'react';

import type { CharacterStage } from './character/CharacterStage';
import { useChatSocket } from './chat/useChatSocket';
import type { ModelInfo } from './character/expressions';
import { CharacterView } from './components/CharacterView';
import { ChatPanel } from './components/ChatPanel';
import { ExpressionPanel } from './components/ExpressionPanel';
import { GestureLegend } from './components/GestureLegend';
import { VisionPanel } from './components/VisionPanel';
import { theme } from './theme';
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
  const chat = useChatSocket({
    onThinking: () => stageRef.current?.setThinking(true),
    onSentence: (text, emotion) => stageRef.current?.say(text, emotion),
    // A finished reply keeps playing its queued sentences; only a failed one stops her thinking.
    onReplyEnd: () => stageRef.current?.setThinking(false),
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
          <CharacterView stageRef={stageRef} onModelLoaded={setModelInfo} />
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
            <ChatPanel connection={chat.connection} chat={chat.chat} onSend={chat.send} onRecheck={chat.recheck} />
            <VisionPanel connection={vision.connection} latest={vision.latest} recentEvents={vision.recentEvents} />
            <ExpressionPanel info={modelInfo} onPreview={handlePreview} />
            <GestureLegend />
          </Stack>
        )}
      </Box>
    </ThemeProvider>
  );
}

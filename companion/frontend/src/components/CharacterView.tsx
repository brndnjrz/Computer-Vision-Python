import { Alert, Box, Button, CircularProgress, Stack, ToggleButton, ToggleButtonGroup, Typography } from '@mui/material';
import { type ChangeEvent, type MutableRefObject, memo, useCallback, useEffect, useRef, useState } from 'react';

import { CharacterStage } from '../character/CharacterStage';
import type { ModelInfo } from '../character/expressions';
import { FRAMING_LABELS, type Framing } from '../character/framing';

export const DEFAULT_MODEL_URL = '/models/character.vrm';

type ModelState =
  | { kind: 'loading' }
  | { kind: 'ready' }
  | { kind: 'empty'; detail: string }
  | { kind: 'error'; message: string };

interface CharacterViewProps {
  /** Filled in with the live stage so the parent can trigger reactions without re-rendering this view. */
  stageRef: MutableRefObject<CharacterStage | null>;
  /** Called with what the model can do after each successful load, and with null when it is unloaded. */
  onModelLoaded?: (info: ModelInfo | null) => void;
  modelUrl?: string;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export const CharacterView = memo(function CharacterView({
  stageRef,
  onModelLoaded,
  modelUrl = DEFAULT_MODEL_URL,
}: CharacterViewProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [state, setState] = useState<ModelState>({ kind: 'loading' });
  const [framing, setFraming] = useState<Framing>('upper');
  const framingRef = useRef(framing);
  framingRef.current = framing;
  const onModelLoadedRef = useRef(onModelLoaded);
  onModelLoadedRef.current = onModelLoaded;

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return undefined;

    let stage: CharacterStage;
    try {
      stage = new CharacterStage(container);
    } catch (error) {
      setState({ kind: 'error', message: `Could not start 3D rendering (WebGL): ${errorMessage(error)}` });
      return undefined;
    }
    stage.setFraming(framingRef.current);
    stageRef.current = stage;

    let cancelled = false;
    stage
      .loadModel(modelUrl)
      .then((info) => {
        if (cancelled) return;
        setState({ kind: 'ready' });
        onModelLoadedRef.current?.(info);
      })
      .catch((error: unknown) => !cancelled && setState({ kind: 'empty', detail: errorMessage(error) }));

    return () => {
      cancelled = true;
      stageRef.current = null;
      onModelLoadedRef.current?.(null);
      stage.dispose();
    };
  }, [modelUrl, stageRef]);

  const handleFile = useCallback(
    async (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      event.target.value = '';
      const stage = stageRef.current;
      if (!file || !stage) return;

      setState({ kind: 'loading' });
      const objectUrl = URL.createObjectURL(file);
      try {
        const info = await stage.loadModel(objectUrl);
        setState({ kind: 'ready' });
        onModelLoadedRef.current?.(info);
      } catch (error) {
        setState({ kind: 'error', message: `Could not load ${file.name}: ${errorMessage(error)}` });
      } finally {
        URL.revokeObjectURL(objectUrl);
      }
    },
    [stageRef],
  );

  const handleFraming = (_: unknown, value: Framing | null) => {
    // Clicking the selected button again re-centres the view (after dragging it around).
    const next = value ?? framing;
    setFraming(next);
    stageRef.current?.setFraming(next);
  };

  return (
    <Box sx={{ position: 'relative', width: '100%', height: '100%' }}>
      <Box ref={containerRef} sx={{ position: 'absolute', inset: 0 }} />

      <input ref={fileInputRef} type="file" accept=".vrm" hidden onChange={handleFile} />

      {state.kind === 'loading' && (
        <Stack sx={overlaySx} alignItems="center" spacing={2}>
          <CircularProgress />
          <Typography>Loading character...</Typography>
        </Stack>
      )}

      {state.kind === 'empty' && (
        <Stack sx={overlaySx} alignItems="center" spacing={2} maxWidth={440}>
          <Typography variant="h6">No character model yet</Typography>
          <Typography color="text.secondary" textAlign="center">
            Save a VRM model as <code>frontend/public/models/character.vrm</code>, or pick a file to try it now. You can
            make your own for free in VRoid Studio.
          </Typography>
          <Button variant="contained" onClick={() => fileInputRef.current?.click()}>
            Choose a .vrm file
          </Button>
          <Typography variant="caption" color="text.secondary">
            Details: {state.detail}
          </Typography>
        </Stack>
      )}

      {state.kind === 'error' && (
        <Stack sx={overlaySx} alignItems="center" spacing={2} maxWidth={440}>
          <Alert severity="error">{state.message}</Alert>
          <Button variant="outlined" onClick={() => fileInputRef.current?.click()}>
            Try another file
          </Button>
        </Stack>
      )}

      {state.kind === 'ready' && (
        <Stack
          direction="row"
          spacing={2}
          alignItems="center"
          sx={{ position: 'absolute', left: 16, bottom: 16, right: 16, pointerEvents: 'none', '& > *': { pointerEvents: 'auto' } }}
        >
          <ToggleButtonGroup size="small" exclusive value={framing} onChange={handleFraming} aria-label="Camera framing">
            {(Object.keys(FRAMING_LABELS) as Framing[]).map((mode) => (
              <ToggleButton key={mode} value={mode}>
                {FRAMING_LABELS[mode]}
              </ToggleButton>
            ))}
          </ToggleButtonGroup>
          <Button size="small" onClick={() => fileInputRef.current?.click()}>
            Change model
          </Button>
          <Typography variant="caption" color="text.secondary" sx={{ display: { xs: 'none', md: 'block' } }}>
            Drag to rotate, scroll to zoom
          </Typography>
        </Stack>
      )}
    </Box>
  );
});

const overlaySx = {
  position: 'absolute',
  top: '50%',
  left: '50%',
  transform: 'translate(-50%, -50%)',
  p: 3,
} as const;

import {
  Alert,
  Box,
  Chip,
  CircularProgress,
  Divider,
  FormControlLabel,
  List,
  ListItem,
  ListItemText,
  Paper,
  Stack,
  Switch,
  Typography,
} from '@mui/material';
import { useState } from 'react';

import { type ConnectionState, GESTURE_LABELS, type GestureEvent, type VisionUpdate } from '../vision/types';

interface VisionPanelProps {
  connection: ConnectionState;
  latest: VisionUpdate | null;
  recentEvents: GestureEvent[];
}

const CONNECTION_CHIP: Record<ConnectionState, { label: string; color: 'default' | 'success' | 'error' }> = {
  connecting: { label: 'Connecting', color: 'default' },
  open: { label: 'Connected', color: 'success' },
  closed: { label: 'Disconnected', color: 'error' },
};

/** Status of the camera pipeline: connection, detected hands, recent gestures and a live preview. */
export function VisionPanel({ connection, latest, recentEvents }: VisionPanelProps) {
  const [showPreview, setShowPreview] = useState(false);
  const chip = CONNECTION_CHIP[connection];
  const status = latest?.status;

  return (
    <Paper elevation={3} sx={{ p: 2 }}>
      <Stack direction="row" alignItems="center" justifyContent="space-between" mb={1}>
        <Typography variant="subtitle1" fontWeight={600}>
          Vision
        </Typography>
        <Chip size="small" label={chip.label} color={chip.color} />
      </Stack>

      <VisionBody connection={connection} latest={latest} />

      {status?.state === 'running' && (
        <>
          <FormControlLabel
            control={<Switch size="small" checked={showPreview} onChange={(_, v) => setShowPreview(v)} />}
            label="Camera preview"
          />
          {showPreview && (
            <Box component="img" src="/api/video" alt="Camera preview" sx={{ width: '100%', borderRadius: 1, mt: 1 }} />
          )}
        </>
      )}

      <Divider sx={{ my: 1.5 }} />
      <Typography variant="subtitle2">Recent gestures</Typography>
      {recentEvents.length === 0 ? (
        <Typography variant="body2" color="text.secondary">
          None yet
        </Typography>
      ) : (
        <List dense disablePadding>
          {recentEvents.map((event) => (
            <ListItem key={event.id} disableGutters>
              <ListItemText primary={GESTURE_LABELS[event.name]} secondary={`${event.handedness} hand`} />
            </ListItem>
          ))}
        </List>
      )}
    </Paper>
  );
}

function VisionBody({ connection, latest }: Pick<VisionPanelProps, 'connection' | 'latest'>) {
  if (connection === 'closed') {
    return (
      <Alert severity="error">
        Can't reach the vision backend. Is it running on port 8000? Retrying automatically.
      </Alert>
    );
  }

  if (latest === null) {
    return (
      <Stack direction="row" spacing={1} alignItems="center">
        <CircularProgress size={16} />
        <Typography variant="body2">Waiting for the camera...</Typography>
      </Stack>
    );
  }

  const { status } = latest;
  if (status.state === 'starting') {
    return (
      <Stack direction="row" spacing={1} alignItems="center">
        <CircularProgress size={16} />
        <Typography variant="body2">Starting camera...</Typography>
      </Stack>
    );
  }
  if (status.state !== 'running') {
    const title = {
      camera_unavailable: 'Camera unavailable',
      model_missing: 'Gesture model missing',
      error: 'Vision error',
    }[status.state];
    return (
      <Alert severity={status.state === 'error' ? 'error' : 'warning'}>
        <strong>{title}.</strong> {status.detail}
      </Alert>
    );
  }

  return (
    <Box>
      <Typography variant="body2" color="text.secondary">
        {latest.fps.toFixed(0)} fps
      </Typography>
      {latest.hands.length === 0 ? (
        <Typography variant="body2" mt={0.5}>
          Show your hand to the camera.
        </Typography>
      ) : (
        latest.hands.map((hand) => (
          <Typography key={hand.handedness} variant="body2" mt={0.5}>
            {hand.handedness} hand: {hand.gesture ? GESTURE_LABELS[hand.gesture] : 'no gesture'}, {hand.fingers_up}{' '}
            {hand.fingers_up === 1 ? 'finger' : 'fingers'} up
          </Typography>
        ))
      )}
    </Box>
  );
}

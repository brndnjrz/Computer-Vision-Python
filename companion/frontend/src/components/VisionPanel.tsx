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

import type { AttentionStatus } from '../attention/AttentionEngine';

import {
  type ConnectionState,
  CUE_LABELS,
  type CueEvent,
  type FeatureState,
  GESTURE_LABELS,
  type GestureEvent,
  type VisionUpdate,
} from '../vision/types';

interface VisionPanelProps {
  connection: ConnectionState;
  latest: VisionUpdate | null;
  recentEvents: GestureEvent[];
  /** Things she noticed about you, newest first. */
  recentCues?: CueEvent[];
  /** Mirror mode: your face and head drive hers. */
  mirrorOn?: boolean;
  onMirrorChange?: (on: boolean) => void;
  /** What her attention engine is doing and why (Phase 5). */
  attention?: AttentionStatus;
}

const DOWNLOAD_HINT = 'Run uv run python scripts/download_model.py in companion/backend; it turns on within a few seconds.';

const CONNECTION_CHIP: Record<ConnectionState, { label: string; color: 'default' | 'success' | 'error' }> = {
  connecting: { label: 'Connecting', color: 'default' },
  open: { label: 'Connected', color: 'success' },
  closed: { label: 'Disconnected', color: 'error' },
};

/** Status of the camera pipeline: connection, detected hands, recent gestures and a live preview. */
export function VisionPanel({
  connection,
  latest,
  recentEvents,
  recentCues = [],
  mirrorOn = false,
  onMirrorChange,
  attention,
}: VisionPanelProps) {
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

      {status?.state === 'running' && latest && <Perception latest={latest} />}

      {status?.state === 'running' && (
        <>
          {onMirrorChange && latest?.perception?.face === 'ready' && (
            <FormControlLabel
              control={<Switch size="small" checked={mirrorOn} onChange={(_, v) => onMirrorChange(v)} />}
              label="Mirror me (your face drives hers)"
            />
          )}
          <FormControlLabel
            control={<Switch size="small" checked={showPreview} onChange={(_, v) => setShowPreview(v)} />}
            label="Camera preview"
          />
          {showPreview && (
            <Box component="img" src="/api/video" alt="Camera preview" sx={{ width: '100%', borderRadius: 1, mt: 1 }} />
          )}
        </>
      )}

      {attention && <AttentionSummary attention={attention} />}

      {recentCues.length > 0 && (
        <>
          <Divider sx={{ my: 1.5 }} />
          <Typography variant="subtitle2">She noticed</Typography>
          <List dense disablePadding>
            {recentCues.map((cue) => (
              <ListItem key={cue.id} disableGutters>
                <ListItemText primary={CUE_LABELS[cue.name]} />
              </ListItem>
            ))}
          </List>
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

const FEATURE_NOTE: Record<Exclude<FeatureState, 'ready'>, string> = {
  off: 'switched off',
  missing: 'model not downloaded',
  error: 'could not load (see the backend log)',
};

/** What she can see of you beyond your hands: face and body, or why she can't. */
function Perception({ latest }: { latest: VisionUpdate }) {
  const status = latest.perception;
  if (!status) return null;
  const { face, body } = latest;
  const missing = status.face === 'missing' || status.body === 'missing' || status.objects === 'missing';

  return (
    <Box mt={0.5}>
      {status.face === 'ready' ? (
        <Typography variant="body2">Face: {describeFace(latest)}</Typography>
      ) : (
        <Typography variant="body2" color="text.secondary">
          Face tracking: {FEATURE_NOTE[status.face]}
        </Typography>
      )}
      {status.body === 'ready' ? (
        <Typography variant="body2">Body: {describeBody(body ?? null)}</Typography>
      ) : (
        <Typography variant="body2" color="text.secondary">
          Body tracking: {FEATURE_NOTE[status.body]}
        </Typography>
      )}
      {status.objects === 'ready' ? (
        <Typography variant="body2">Objects: {describeObjects(latest)}</Typography>
      ) : (
        status.objects && (
          <Typography variant="body2" color="text.secondary">
            Object labels: {FEATURE_NOTE[status.objects]}
          </Typography>
        )
      )}
      {missing && (
        <Typography variant="caption" color="text.secondary" component="p">
          {DOWNLOAD_HINT}
        </Typography>
      )}
      {face && !face.detected && latest.present && status.face === 'ready' && (
        <Typography variant="caption" color="text.secondary" component="p">
          She knows you're still there.
        </Typography>
      )}
    </Box>
  );
}

function describeFace(latest: VisionUpdate): string {
  const face = latest.face;
  if (!face || !face.detected) return latest.present ? 'turned away' : 'nobody there';
  if (!face.calibrated) return 'learning your face...';
  const parts = [face.facing ? 'looking at her' : 'looking away'];
  if (face.smile > 0.35) parts.push('smiling');
  if (face.brows > 0.3) parts.push('eyebrows up');
  if (Math.abs(face.roll) > 12) parts.push('head tilted');
  return parts.join(', ');
}

/** "cup (in your right hand), book (pointed at), laptop" with what she is talking about marked. */
export function describeObjects(latest: VisionUpdate): string {
  const objects = latest.objects ?? [];
  if (objects.length === 0) return 'none in view';
  return objects
    .map((object) => {
      const notes: string[] = [];
      if (object.held_by) notes.push(`in your ${object.held_by.toLowerCase()} hand`);
      if (object.pointed) notes.push('pointed at');
      if (object.id === latest.focus_id) notes.push('she is looking at it');
      return notes.length ? `${object.label} (${notes.join(', ')})` : object.label;
    })
    .join(', ');
}

function describeBody(body: VisionUpdate['body']): string {
  if (!body || !body.visible) return 'shoulders not in view';
  const parts = ['in view'];
  if (body.shrugging) parts.push('shrugging');
  if (body.arms_crossed) parts.push('arms crossed');
  return parts.join(', ');
}

function attentionLine(attention: AttentionStatus): string {
  if (attention.waiting) return 'Waiting for you to look back';
  return attention.mode === 'standby' ? 'Resting: nobody there' : 'With you';
}

/** Her attention state, and what she decided about the last few things she noticed. */
function AttentionSummary({ attention }: { attention: AttentionStatus }) {
  return (
    <>
      <Divider sx={{ my: 1.5 }} />
      <Typography variant="subtitle2">Attention: {attentionLine(attention)}</Typography>
      {attention.decisions.length > 0 && (
        <List dense disablePadding>
          {attention.decisions.slice(0, 4).map((decision) => (
            <ListItem key={`${decision.at}-${decision.input}`} disableGutters>
              <ListItemText primary={decision.input} secondary={decision.outcome} />
            </ListItem>
          ))}
        </List>
      )}
    </>
  );
}

import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  FormControlLabel,
  IconButton,
  LinearProgress,
  Paper,
  Stack,
  SvgIcon,
  Switch,
  TextField,
  Tooltip,
  Typography,
} from '@mui/material';
import { type FormEvent, type KeyboardEvent, useEffect, useRef, useState } from 'react';

import type { ChatEntry, ChatState } from '../chat/chatState';
import { MAX_MESSAGE_CHARS } from '../chat/types';
import type { ConnectionState } from '../vision/types';
import type { HandsFreeState } from '../voice/useHandsFree';
import type { TalkState } from '../voice/usePushToTalk';

interface ChatPanelProps {
  connection: ConnectionState;
  chat: ChatState;
  onSend: (text: string) => void;
  onRecheck: () => void;
  voiceOn: boolean;
  onVoiceChange: (on: boolean) => void;
  /** Push-to-talk: whether you are talking now, and why the last try didn't send. */
  talk: { state: TalkState; hint: string | null };
  onTalkPress: () => void;
  onTalkRelease: () => void;
  /** Hands-free: switched on, what the microphone is doing, and how loud it hears you. */
  handsFree: { on: boolean; state: HandsFreeState; error: string | null; level: number; threshold: number };
  onHandsFreeChange: (on: boolean) => void;
  /** Show her: the next message (typed or spoken) goes with a camera frame, for a close look. */
  lookOn?: boolean;
  onLookChange?: (on: boolean) => void;
}

interface ChipInfo {
  label: string;
  color: 'default' | 'success' | 'warning' | 'error';
}

function statusChip(connection: ConnectionState, chat: ChatState): ChipInfo {
  if (connection === 'connecting') return { label: 'Connecting', color: 'default' };
  if (connection === 'closed') return { label: 'Disconnected', color: 'error' };
  switch (chat.status?.state) {
    case 'ready':
      return { label: chat.status.model, color: 'success' };
    case 'unavailable':
      return { label: 'Model offline', color: 'warning' };
    case 'model_missing':
      return { label: 'Model missing', color: 'warning' };
    default:
      return { label: 'Checking', color: 'default' };
  }
}

/** Type to her; her replies appear sentence by sentence while her face follows along. */
export function ChatPanel({
  connection,
  chat,
  onSend,
  onRecheck,
  voiceOn,
  onVoiceChange,
  talk,
  onTalkPress,
  onTalkRelease,
  handsFree,
  onHandsFreeChange,
  lookOn = false,
  onLookChange,
}: ChatPanelProps) {
  const [draft, setDraft] = useState('');
  const listRef = useRef<HTMLDivElement>(null);
  const chip = statusChip(connection, chat);
  const ready = connection === 'open' && chat.status?.state === 'ready';
  const canSend = ready && !chat.busy && draft.trim().length > 0;
  const voiceReady = chat.voice?.state === 'ready';
  const hearingReady = chat.hearing?.state === 'ready';
  const canTalk = ready && hearingReady && !chat.busy;
  const talking = talk.state !== 'idle';
  const canHandsFree = ready && hearingReady;
  const pushToTalk = hearingReady && !handsFree.on;

  useEffect(() => {
    const list = listRef.current;
    if (list) list.scrollTop = list.scrollHeight;
  }, [chat.entries]);

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    if (!canSend) return;
    onSend(draft);
    setDraft('');
  };

  const handleKey = (event: KeyboardEvent<HTMLDivElement>) => {
    // Enter sends; Shift+Enter starts a new line.
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <Paper elevation={3} sx={{ p: 2 }}>
      <Stack direction="row" alignItems="center" justifyContent="space-between" mb={1}>
        <Typography variant="subtitle1" fontWeight={600}>
          Chat with {chat.companion}
        </Typography>
        <Stack direction="row" alignItems="center" spacing={1}>
          <FormControlLabel
            sx={{ mr: 0 }}
            control={
              <Switch
                size="small"
                checked={voiceOn && voiceReady}
                disabled={!voiceReady}
                onChange={(_, on) => onVoiceChange(on)}
              />
            }
            label={<Typography variant="caption">Voice</Typography>}
          />
          <Chip size="small" label={chip.label} color={chip.color} />
        </Stack>
      </Stack>

      <ChatNotice connection={connection} chat={chat} onRecheck={onRecheck} />
      {ready && chat.voice && !voiceReady && chat.voice.state !== 'disabled' && (
        <Alert severity="info" sx={{ mt: 1 }}>
          She'll reply in text only. {chat.voice.detail}
        </Alert>
      )}
      {ready && chat.hearing && !hearingReady && chat.hearing.state !== 'disabled' && (
        <Alert severity="info" sx={{ mt: 1 }}>
          Push-to-talk isn't set up, so type to her for now. {chat.hearing.detail}
        </Alert>
      )}

      <Box
        ref={listRef}
        role="log"
        aria-label="Conversation"
        sx={{ maxHeight: 280, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 1, my: 1 }}
      >
        {chat.entries.length === 0 ? (
          <Typography variant="body2" color="text.secondary">
            {ready
              ? `Say hi to ${chat.companion}. She answers with ${chat.status?.model}, running on your Mac.`
              : 'Your conversation will appear here.'}
          </Typography>
        ) : (
          chat.entries.map((entry) => <ChatBubble key={entry.id} entry={entry} companion={chat.companion} />)
        )}
      </Box>

      <Box component="form" onSubmit={submit} sx={{ display: 'flex', gap: 1, alignItems: 'flex-end' }}>
        <TextField
          fullWidth
          multiline
          maxRows={3}
          size="small"
          placeholder={ready ? 'Type a message' : 'Waiting for the model'}
          value={draft}
          disabled={!ready}
          onChange={(event) => setDraft(event.target.value.slice(0, MAX_MESSAGE_CHARS))}
          onKeyDown={handleKey}
          inputProps={{ 'aria-label': 'Message' }}
        />
        {onLookChange && (
          <Tooltip title={lookOn ? 'She takes a close look with your next message' : 'Show her something: she looks closely with your next message'}>
            <span>
              <IconButton
                aria-label="Show her through the camera"
                aria-pressed={lookOn}
                color={lookOn ? 'secondary' : 'default'}
                disabled={!ready}
                onClick={() => onLookChange(!lookOn)}
                sx={{ border: 1, borderColor: lookOn ? 'secondary.main' : 'divider' }}
              >
                <CameraIcon />
              </IconButton>
            </span>
          </Tooltip>
        )}
        {pushToTalk && (
          <Tooltip title={talking ? 'Let go to send' : 'Hold to talk (or hold Space)'}>
            <span>
              <IconButton
                aria-label={talking ? 'Listening, let go to send' : 'Hold to talk'}
                aria-pressed={talking}
                color={talking ? 'error' : 'primary'}
                disabled={!canTalk && !talking}
                // Pointer capture keeps the release coming here even if the pointer slides off.
                onPointerDown={(event) => {
                  onTalkPress();
                  try {
                    event.currentTarget.setPointerCapture(event.pointerId);
                  } catch {
                    // Without capture, sliding off the button still ends the press (onPointerCancel/blur).
                  }
                }}
                onPointerUp={onTalkRelease}
                onPointerCancel={onTalkRelease}
                onContextMenu={(event) => event.preventDefault()} // a long press on touch screens
                sx={{ border: 1, borderColor: talking ? 'error.main' : 'divider' }}
              >
                <MicIcon />
              </IconButton>
            </span>
          </Tooltip>
        )}
        <Button type="submit" variant="contained" disabled={!canSend}>
          Send
        </Button>
      </Box>
      {pushToTalk && (
        <Typography
          variant="caption"
          display="block"
          mt={0.5}
          color={talking ? 'error.main' : talk.hint ? 'warning.main' : 'text.secondary'}
          role="status"
        >
          {talking
            ? 'Listening. Let go to send.'
            : (talk.hint ?? 'Hold the mic button, or hold Space when you are not typing, to talk.')}
        </Typography>
      )}
      {hearingReady && (
        <HandsFreeControls handsFree={handsFree} disabled={!canHandsFree} onChange={onHandsFreeChange} />
      )}
    </Paper>
  );
}

function handsFreeStatus({ state, error }: ChatPanelProps['handsFree']): string {
  switch (state) {
    case 'starting':
      return 'Opening the microphone';
    case 'waiting':
      return 'Listening. Just talk, and talk over her to interrupt.';
    case 'hearing':
      return 'Hearing you';
    case 'error':
      return error ?? "The microphone couldn't start.";
    default:
      return 'Talk without holding anything. Headphones work best.';
  }
}

/** The hands-free switch, what it is doing, and a meter of how loud the microphone hears you. */
function HandsFreeControls({
  handsFree,
  disabled,
  onChange,
}: {
  handsFree: ChatPanelProps['handsFree'];
  disabled: boolean;
  onChange: (on: boolean) => void;
}) {
  const listening = handsFree.on && (handsFree.state === 'waiting' || handsFree.state === 'hearing');
  const loudEnough = handsFree.level > handsFree.threshold;
  // Full scale is twice the speech threshold, so the bar is half full where speech starts to count.
  const meter = Math.min(100, (handsFree.level / Math.max(handsFree.threshold * 2, 1e-6)) * 100);
  return (
    <Box mt={1}>
      <Stack direction="row" alignItems="center" spacing={1}>
        <FormControlLabel
          sx={{ mr: 0 }}
          control={
            <Switch size="small" checked={handsFree.on} disabled={disabled} onChange={(_, on) => onChange(on)} />
          }
          label={<Typography variant="caption">Hands-free</Typography>}
        />
        <Typography
          variant="caption"
          role="status"
          color={handsFree.state === 'error' ? 'warning.main' : handsFree.state === 'hearing' ? 'success.main' : 'text.secondary'}
          sx={{ flex: 1 }}
        >
          {handsFreeStatus(handsFree)}
        </Typography>
      </Stack>
      {listening && (
        <LinearProgress
          variant="determinate"
          value={meter}
          color={loudEnough ? 'success' : 'inherit'}
          aria-label="Microphone level"
          sx={{ mt: 0.5, height: 4, borderRadius: 2, opacity: 0.8 }}
        />
      )}
    </Box>
  );
}

/** The Material "mic" icon, drawn here to avoid adding an icon package for one icon. */
function MicIcon() {
  return (
    <SvgIcon fontSize="small">
      <path d="M12 14c1.66 0 2.99-1.34 2.99-3L15 5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3zm5.3-3c0 3-2.54 5.1-5.3 5.1S6.7 14 6.7 11H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c3.28-.48 6-3.3 6-6.72h-1.7z" />
    </SvgIcon>
  );
}

/** The Material "photo camera" icon. */
function CameraIcon() {
  return (
    <SvgIcon fontSize="small">
      <circle cx="12" cy="12" r="3.2" />
      <path d="M9 2 7.17 4H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V6c0-1.1-.9-2-2-2h-3.17L15 2H9zm3 15c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5z" />
    </SvgIcon>
  );
}

function ChatNotice({ connection, chat, onRecheck }: Pick<ChatPanelProps, 'connection' | 'chat' | 'onRecheck'>) {
  if (connection === 'closed') {
    return (
      <Alert severity="error">
        Can't reach the backend. Start it from companion/backend with{' '}
        <code>uv run uvicorn main:app --reload --port 8000</code>.
      </Alert>
    );
  }
  if (connection === 'connecting' || !chat.status) {
    return (
      <Stack direction="row" spacing={1} alignItems="center">
        <CircularProgress size={16} />
        <Typography variant="body2" color="text.secondary">
          Connecting to the chat model
        </Typography>
      </Stack>
    );
  }
  if (chat.status.state !== 'ready') {
    return (
      <Alert
        severity="warning"
        action={
          <Button color="inherit" size="small" onClick={onRecheck}>
            Check again
          </Button>
        }
      >
        {chat.status.detail}
      </Alert>
    );
  }
  return null;
}

function ChatBubble({ entry, companion }: { entry: ChatEntry; companion: string }) {
  if (entry.role === 'error') {
    return (
      <Alert severity="error" variant="outlined" sx={{ py: 0 }}>
        {entry.text}
      </Alert>
    );
  }
  const mine = entry.role === 'user';
  const text = mine ? entry.text : entry.sentences.map((s) => s.text).join(' ');
  const thinking = !mine && entry.pending && entry.sentences.length === 0;
  const looking = !mine && entry.looking === true;
  const transcribing = mine && entry.transcribing === true;
  return (
    <Box
      sx={{
        alignSelf: mine ? 'flex-end' : 'flex-start',
        maxWidth: '85%',
        px: 1.5,
        py: 0.75,
        borderRadius: 2,
        bgcolor: mine ? 'primary.dark' : 'action.hover',
      }}
    >
      {!mine && (
        <Typography variant="caption" color="text.secondary" display="block">
          {companion}
        </Typography>
      )}
      {transcribing ? (
        <Stack direction="row" spacing={1} alignItems="center" aria-label="Turning your recording into text">
          <CircularProgress size={12} color="inherit" />
          <Typography variant="body2">Hearing you</Typography>
        </Stack>
      ) : thinking ? (
        <Stack
          direction="row"
          spacing={1}
          alignItems="center"
          aria-label={looking ? `${companion} is taking a look` : `${companion} is thinking`}
        >
          <CircularProgress size={12} />
          <Typography variant="body2" color="text.secondary">
            {looking ? 'Taking a look' : 'Thinking'}
          </Typography>
        </Stack>
      ) : (
        <Typography variant="body2" sx={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
          {text}
        </Typography>
      )}
    </Box>
  );
}

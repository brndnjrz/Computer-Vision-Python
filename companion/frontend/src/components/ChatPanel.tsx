import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  FormControlLabel,
  Paper,
  Stack,
  Switch,
  TextField,
  Typography,
} from '@mui/material';
import { type FormEvent, type KeyboardEvent, useEffect, useRef, useState } from 'react';

import type { ChatEntry, ChatState } from '../chat/chatState';
import { MAX_MESSAGE_CHARS } from '../chat/types';
import type { ConnectionState } from '../vision/types';

interface ChatPanelProps {
  connection: ConnectionState;
  chat: ChatState;
  onSend: (text: string) => void;
  onRecheck: () => void;
  voiceOn: boolean;
  onVoiceChange: (on: boolean) => void;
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
export function ChatPanel({ connection, chat, onSend, onRecheck, voiceOn, onVoiceChange }: ChatPanelProps) {
  const [draft, setDraft] = useState('');
  const listRef = useRef<HTMLDivElement>(null);
  const chip = statusChip(connection, chat);
  const ready = connection === 'open' && chat.status?.state === 'ready';
  const canSend = ready && !chat.busy && draft.trim().length > 0;
  const voiceReady = chat.voice?.state === 'ready';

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
        <Button type="submit" variant="contained" disabled={!canSend}>
          Send
        </Button>
      </Box>
    </Paper>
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
      {thinking ? (
        <Stack direction="row" spacing={1} alignItems="center" aria-label={`${companion} is thinking`}>
          <CircularProgress size={12} />
          <Typography variant="body2" color="text.secondary">
            Thinking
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

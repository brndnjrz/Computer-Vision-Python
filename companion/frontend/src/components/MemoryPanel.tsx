import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  DialogTitle,
  IconButton,
  Paper,
  Stack,
  SvgIcon,
  Tooltip,
  Typography,
} from '@mui/material';
import { useState } from 'react';

import type { Memory } from '../api/memories';
import type { MemoriesState } from '../memory/useMemories';

interface MemoryPanelProps {
  companion: string;
  memories: Omit<MemoriesState, 'refresh'> & { refresh?: () => void };
}

function shortDate(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

/** Everything she remembers about you, and the way to make her forget any of it. */
export function MemoryPanel({ companion, memories }: MemoryPanelProps) {
  const { data, loading, error, refresh, forget, forgetAll } = memories;
  const [confirming, setConfirming] = useState(false);
  const facts = data?.memories.filter((m) => m.kind === 'fact') ?? [];
  const conversations = data?.memories.filter((m) => m.kind === 'conversation') ?? [];
  const empty = data !== null && data.memories.length === 0;
  const profile = data?.profile ?? null;

  return (
    <Paper elevation={3} sx={{ p: 2 }}>
      <Stack direction="row" alignItems="center" justifyContent="space-between" mb={0.5}>
        <Typography variant="subtitle1" fontWeight={600}>
          What {companion} remembers
        </Typography>
        {data?.enabled && data.memories.length > 0 && (
          <Button size="small" color="error" onClick={() => setConfirming(true)}>
            Forget everything
          </Button>
        )}
      </Stack>

      {error && (
        <Alert
          severity="error"
          sx={{ mb: 1 }}
          action={
            refresh && (
              <Button color="inherit" size="small" onClick={refresh}>
                Retry
              </Button>
            )
          }
        >
          {error}
        </Alert>
      )}

      {profile && <ProfileView profile={profile} />}

      {loading && data === null ? (
        <Stack direction="row" spacing={1} alignItems="center">
          <CircularProgress size={16} />
          <Typography variant="body2" color="text.secondary">
            Opening her memory
          </Typography>
        </Stack>
      ) : data && !data.enabled ? (
        <Typography variant="body2" color="text.secondary">
          Memory is switched off (MEMORY_ENABLED=false), so she forgets everything when the app closes.
        </Typography>
      ) : empty ? (
        <Typography variant="body2" color="text.secondary">
          {profile ? 'Nothing else yet.' : 'Nothing yet.'} She picks things up as you talk, or say "remember
          that..." and she keeps it. It all stays on this Mac.
        </Typography>
      ) : (
        <Box sx={{ maxHeight: 260, overflowY: 'auto' }}>
          {facts.length > 0 && <MemoryList title="About you" items={facts} onForget={forget} />}
          {conversations.length > 0 && (
            <MemoryList title="Past conversations" items={conversations} onForget={forget} />
          )}
        </Box>
      )}

      <Dialog open={confirming} onClose={() => setConfirming(false)}>
        <DialogTitle>Forget everything?</DialogTitle>
        <DialogContent>
          <DialogContentText>
            {companion} will forget all {data?.memories.length ?? 0} things she remembers about you. This can't be
            undone.
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirming(false)}>Keep them</Button>
          <Button
            color="error"
            onClick={() => {
              setConfirming(false);
              forgetAll();
            }}
          >
            Forget everything
          </Button>
        </DialogActions>
      </Dialog>
    </Paper>
  );
}

/** Who you are, in your own words: she has it in mind in every reply. Edited as a file, not here. */
function ProfileView({ profile }: { profile: string }) {
  const [open, setOpen] = useState(false);
  return (
    <Box mb={1}>
      <Stack direction="row" alignItems="center" justifyContent="space-between">
        <Typography variant="caption" color="text.secondary" component="h3" sx={{ fontWeight: 600 }}>
          Who you are
        </Typography>
        <Button size="small" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
          {open ? 'Hide' : 'Show'}
        </Button>
      </Stack>
      {open ? (
        <Typography
          variant="body2"
          sx={{ whiteSpace: 'pre-wrap', maxHeight: 200, overflowY: 'auto', bgcolor: 'action.hover', borderRadius: 1, p: 1 }}
        >
          {profile}
        </Typography>
      ) : (
        <Typography variant="body2" color="text.secondary" noWrap>
          {profile.split(/\s+/).slice(0, 12).join(' ')}...
        </Typography>
      )}
      <Typography variant="caption" color="text.secondary" display="block">
        From backend/data/profile.md. Edit that file to change it; she uses it from her next reply.
      </Typography>
    </Box>
  );
}

function MemoryList({ title, items, onForget }: { title: string; items: Memory[]; onForget: (id: number) => void }) {
  return (
    <Box mb={1}>
      <Typography variant="caption" color="text.secondary" component="h3" sx={{ fontWeight: 600 }}>
        {title}
      </Typography>
      <Stack component="ul" spacing={0.5} sx={{ listStyle: 'none', p: 0, m: 0 }}>
        {items.map((memory) => (
          <Stack component="li" key={memory.id} direction="row" alignItems="flex-start" spacing={1}>
            <Box sx={{ flex: 1, minWidth: 0 }}>
              <Typography variant="body2" sx={{ wordBreak: 'break-word' }}>
                {memory.text}
              </Typography>
              <Stack direction="row" spacing={0.5} alignItems="center">
                <Typography variant="caption" color="text.secondary">
                  {shortDate(memory.created_at)}
                </Typography>
                {memory.source === 'asked' && <Chip size="small" label="You asked" sx={{ height: 18, fontSize: 11 }} />}
              </Stack>
            </Box>
            <Tooltip title="Forget this">
              <IconButton size="small" aria-label={`Forget: ${memory.text}`} onClick={() => onForget(memory.id)}>
                <CloseIcon />
              </IconButton>
            </Tooltip>
          </Stack>
        ))}
      </Stack>
    </Box>
  );
}

/** The Material "close" icon, drawn here to avoid adding an icon package. */
function CloseIcon() {
  return (
    <SvgIcon fontSize="small">
      <path d="M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z" />
    </SvgIcon>
  );
}

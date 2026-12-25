import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import { type ChatState, INITIAL_CHAT } from '../chat/chatState';
import { ChatPanel } from './ChatPanel';

const ready: ChatState = {
  ...INITIAL_CHAT,
  status: { state: 'ready', model: 'llama3.2', detail: null },
  voice: { state: 'ready', voice: 'af_heart', detail: null },
};

function renderPanel(chat: ChatState, connection: 'connecting' | 'open' | 'closed' = 'open', voiceOn = true) {
  const onSend = vi.fn();
  const onRecheck = vi.fn();
  const onVoiceChange = vi.fn();
  render(
    <ChatPanel
      connection={connection}
      chat={chat}
      onSend={onSend}
      onRecheck={onRecheck}
      voiceOn={voiceOn}
      onVoiceChange={onVoiceChange}
    />,
  );
  return { onSend, onRecheck, onVoiceChange };
}

describe('ChatPanel', () => {
  it('invites you to say hi when nothing has been said yet', () => {
    renderPanel(ready);
    expect(screen.getByText(/Say hi to Nova/)).toBeInTheDocument();
    expect(screen.getByText('llama3.2')).toBeInTheDocument();
  });

  it('sends with Enter and clears the box', async () => {
    const { onSend } = renderPanel(ready);
    const box = screen.getByLabelText('Message');
    await userEvent.type(box, 'hello there{Enter}');
    expect(onSend).toHaveBeenCalledWith('hello there');
    expect(box).toHaveValue('');
  });

  it('does not send while she is still replying', async () => {
    const busy: ChatState = {
      ...ready,
      busy: true,
      entries: [
        { id: 1, role: 'user', text: 'hi' },
        { id: 2, role: 'companion', sentences: [], pending: true },
      ],
    };
    const { onSend } = renderPanel(busy);
    expect(screen.getByLabelText('Nova is thinking')).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText('Message'), 'again{Enter}');
    expect(onSend).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled();
  });

  it('shows her reply and any error in the conversation', () => {
    renderPanel({
      ...ready,
      entries: [
        { id: 1, role: 'companion', sentences: [{ text: 'Hi!', emotion: 'Excited' }, { text: 'How are you?', emotion: null }], pending: false },
        { id: 2, role: 'error', text: 'The model took too long to answer.' },
      ],
    });
    expect(screen.getByText('Hi! How are you?')).toBeInTheDocument();
    expect(screen.getByText('The model took too long to answer.')).toBeInTheDocument();
  });

  it('explains how to fix a missing model and can check again', async () => {
    const { onRecheck } = renderPanel({
      ...INITIAL_CHAT,
      status: { state: 'model_missing', model: 'llama3.2', detail: "Run `ollama pull llama3.2` in a terminal." },
    });
    expect(screen.getByText(/ollama pull llama3.2/)).toBeInTheDocument();
    expect(screen.getByLabelText('Message')).toBeDisabled();
    await userEvent.click(screen.getByRole('button', { name: 'Check again' }));
    expect(onRecheck).toHaveBeenCalled();
  });

  it('turns her voice off and on', async () => {
    const { onVoiceChange } = renderPanel(ready);
    const toggle = screen.getByRole('checkbox', { name: 'Voice' });
    expect(toggle).toBeChecked();
    await userEvent.click(toggle);
    expect(onVoiceChange).toHaveBeenCalledWith(false);
  });

  it('explains when her voice is not set up, and still lets you chat', () => {
    renderPanel({
      ...ready,
      voice: { state: 'model_missing', voice: 'af_heart', detail: 'Run `uv run python scripts/download_voice.py`.' },
    });
    expect(screen.getByText(/text only/)).toBeInTheDocument();
    expect(screen.getByText(/download_voice.py/)).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: 'Voice' })).toBeDisabled();
    expect(screen.getByLabelText('Message')).toBeEnabled();
  });

  it('says how to start the backend when it is unreachable', () => {
    renderPanel(INITIAL_CHAT, 'closed');
    expect(screen.getByText('Disconnected')).toBeInTheDocument();
    expect(screen.getByText(/uv run uvicorn main:app/)).toBeInTheDocument();
  });
});

import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import { type ChatState, INITIAL_CHAT } from '../chat/chatState';
import { ChatPanel } from './ChatPanel';

const ready: ChatState = {
  ...INITIAL_CHAT,
  status: { state: 'ready', model: 'llama3.2', detail: null },
  voice: { state: 'ready', voice: 'af_heart', detail: null },
  hearing: { state: 'ready', model: 'small.en', detail: null },
};

const IDLE_TALK = { state: 'idle' as const, hint: null };
type HandsFreeProp = Parameters<typeof ChatPanel>[0]['handsFree'];
const HANDS_FREE_OFF: HandsFreeProp = { on: false, state: 'off', error: null, level: 0, threshold: 0.012 };

function renderPanel(
  chat: ChatState,
  connection: 'connecting' | 'open' | 'closed' = 'open',
  voiceOn = true,
  talk: { state: 'idle' | 'starting' | 'recording'; hint: string | null } = IDLE_TALK,
  handsFree: HandsFreeProp = HANDS_FREE_OFF,
) {
  const onHandsFreeChange = vi.fn();
  const onSend = vi.fn();
  const onRecheck = vi.fn();
  const onVoiceChange = vi.fn();
  const onTalkPress = vi.fn();
  const onTalkRelease = vi.fn();
  render(
    <ChatPanel
      connection={connection}
      chat={chat}
      onSend={onSend}
      onRecheck={onRecheck}
      voiceOn={voiceOn}
      onVoiceChange={onVoiceChange}
      talk={talk}
      onTalkPress={onTalkPress}
      onTalkRelease={onTalkRelease}
      handsFree={handsFree}
      onHandsFreeChange={onHandsFreeChange}
    />,
  );
  return { onSend, onRecheck, onVoiceChange, onTalkPress, onTalkRelease, onHandsFreeChange };
}

describe('ChatPanel', () => {
  it('invites you to say hi when nothing has been said yet', () => {
    renderPanel(ready);
    expect(screen.getByText(/Say hi to NOVA/)).toBeInTheDocument();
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
    expect(screen.getByLabelText('NOVA is thinking')).toBeInTheDocument();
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

  it('talks while you hold the mic button and sends when you let go', () => {
    const { onTalkPress, onTalkRelease } = renderPanel(ready);
    const mic = screen.getByRole('button', { name: 'Hold to talk' });
    fireEvent.pointerDown(mic, { pointerId: 1 });
    expect(onTalkPress).toHaveBeenCalledTimes(1);
    expect(onTalkRelease).not.toHaveBeenCalled();
    fireEvent.pointerUp(mic, { pointerId: 1 });
    expect(onTalkRelease).toHaveBeenCalledTimes(1);
  });

  it('shows that she is listening while you talk', () => {
    renderPanel(ready, 'open', true, { state: 'recording', hint: null });
    expect(screen.getByRole('button', { name: 'Listening, let go to send' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText('Listening. Let go to send.')).toBeInTheDocument();
  });

  it('explains why the last recording was not sent', () => {
    renderPanel(ready, 'open', true, { state: 'idle', hint: 'Hold the button the whole time you talk.' });
    expect(screen.getByText('Hold the button the whole time you talk.')).toBeInTheDocument();
  });

  it('can not talk while she is replying', () => {
    renderPanel({ ...ready, busy: true });
    expect(screen.getByRole('button', { name: 'Hold to talk' })).toBeDisabled();
  });

  it('says what to run when push-to-talk is not set up', () => {
    renderPanel({
      ...ready,
      hearing: { state: 'model_missing', model: 'small.en', detail: 'Run download_hearing.py.' },
    });
    expect(screen.queryByRole('button', { name: 'Hold to talk' })).not.toBeInTheDocument();
    expect(screen.getByText(/Push-to-talk isn't set up/)).toHaveTextContent('Run download_hearing.py.');
  });

  it('shows your recording as "hearing you" until the words come back', () => {
    renderPanel({ ...ready, busy: true, entries: [{ id: 1, role: 'user', text: '', transcribing: true }] });
    expect(screen.getByLabelText('Turning your recording into text')).toBeInTheDocument();
  });

  it('turns hands-free on', async () => {
    const { onHandsFreeChange } = renderPanel(ready);
    await userEvent.click(screen.getByRole('checkbox', { name: 'Hands-free' }));
    expect(onHandsFreeChange).toHaveBeenCalledWith(true);
  });

  it('while hands-free listens, shows the mic level and hides push-to-talk', () => {
    renderPanel(ready, 'open', true, IDLE_TALK, { on: true, state: 'waiting', error: null, level: 0.03, threshold: 0.012 });
    expect(screen.getByText(/Listening. Just talk/)).toBeInTheDocument();
    expect(screen.getByLabelText('Microphone level')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Hold to talk' })).not.toBeInTheDocument();
  });

  it('says when hands-free is hearing you', () => {
    renderPanel(ready, 'open', true, IDLE_TALK, { on: true, state: 'hearing', error: null, level: 0.1, threshold: 0.012 });
    expect(screen.getByText('Hearing you')).toBeInTheDocument();
  });

  it('explains a hands-free microphone problem', () => {
    renderPanel(ready, 'open', true, IDLE_TALK, { on: true, state: 'error', error: 'Microphone access is blocked.', level: 0, threshold: 0.012 });
    expect(screen.getByText('Microphone access is blocked.')).toBeInTheDocument();
  });

  it('the camera button asks her to look with your next message', async () => {
    const onLookChange = vi.fn();
    const props = {
      connection: 'open' as const,
      chat: ready,
      onSend: vi.fn(),
      onRecheck: vi.fn(),
      voiceOn: true,
      onVoiceChange: vi.fn(),
      talk: IDLE_TALK,
      onTalkPress: vi.fn(),
      onTalkRelease: vi.fn(),
      handsFree: HANDS_FREE_OFF,
      onHandsFreeChange: vi.fn(),
      onLookChange,
    };
    const { rerender } = render(<ChatPanel {...props} lookOn={false} />);
    const button = screen.getByRole('button', { name: 'Show her through the camera' });
    expect(button).toHaveAttribute('aria-pressed', 'false');
    await userEvent.click(button);
    expect(onLookChange).toHaveBeenCalledWith(true);
    rerender(<ChatPanel {...props} lookOn />);
    expect(screen.getByRole('button', { name: 'Show her through the camera' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('says she is taking a look while she looks', () => {
    renderPanel({ ...ready, busy: true, entries: [{ id: 1, role: 'companion', sentences: [], pending: true, looking: true }] });
    expect(screen.getByLabelText('NOVA is taking a look')).toBeInTheDocument();
  });
});

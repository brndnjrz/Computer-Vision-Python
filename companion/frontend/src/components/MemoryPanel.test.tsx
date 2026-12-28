import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import type { Memory } from '../api/memories';
import { MemoryPanel } from './MemoryPanel';

const fact: Memory = {
  id: 1,
  kind: 'fact',
  text: 'Their sister is called Ana.',
  source: 'asked',
  pinned: true,
  created_at: '2026-12-27T20:00:00-05:00',
  updated_at: '2026-12-27T20:00:00-05:00',
  last_used_at: null,
};
const talk: Memory = { ...fact, id: 2, kind: 'conversation', text: 'You talked about their bakery job.', source: 'noticed', pinned: false };

function panel(state: Partial<Parameters<typeof MemoryPanel>[0]['memories']> = {}) {
  const memories = {
    data: { enabled: true, memories: [fact, talk] },
    loading: false,
    error: null,
    refresh: vi.fn(),
    forget: vi.fn(),
    forgetAll: vi.fn(),
    ...state,
  };
  render(<MemoryPanel companion="NOVA" memories={memories} />);
  return memories;
}

describe('MemoryPanel', () => {
  it('lists what she knows about you and past conversations', () => {
    panel();
    expect(screen.getByText('About you')).toBeInTheDocument();
    expect(screen.getByText('Their sister is called Ana.')).toBeInTheDocument();
    expect(screen.getByText('You asked')).toBeInTheDocument();
    expect(screen.getByText('Past conversations')).toBeInTheDocument();
    expect(screen.getByText('You talked about their bakery job.')).toBeInTheDocument();
  });

  it('forgets one thing', async () => {
    const memories = panel();
    await userEvent.click(screen.getByRole('button', { name: 'Forget: Their sister is called Ana.' }));
    expect(memories.forget).toHaveBeenCalledWith(1);
  });

  it('asks before forgetting everything', async () => {
    const memories = panel();
    await userEvent.click(screen.getByRole('button', { name: 'Forget everything' }));
    const dialog = screen.getByRole('dialog');
    expect(within(dialog).getByText(/forget all 2 things/)).toBeInTheDocument();
    await userEvent.click(within(dialog).getByRole('button', { name: 'Keep them' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(memories.forgetAll).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole('button', { name: 'Forget everything' }));
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Forget everything' }));
    expect(memories.forgetAll).toHaveBeenCalledOnce();
  });

  it('shows loading, empty and switched-off states', () => {
    const { unmount } = render(
      <MemoryPanel companion="NOVA" memories={{ data: null, loading: true, error: null, forget: vi.fn(), forgetAll: vi.fn() }} />,
    );
    expect(screen.getByText('Opening her memory')).toBeInTheDocument();
    unmount();
    panel({ data: { enabled: true, memories: [] } });
    expect(screen.getByText(/Nothing yet/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Forget everything' })).not.toBeInTheDocument();
  });

  it('says when memory is off', () => {
    panel({ data: { enabled: false, memories: [] } });
    expect(screen.getByText(/Memory is switched off/)).toBeInTheDocument();
  });

  it('shows an error with a retry', async () => {
    const memories = panel({ data: null, error: "Can't reach the backend." });
    expect(screen.getByText("Can't reach the backend.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(memories.refresh).toHaveBeenCalled();
  });
});

describe('MemoryPanel profile', () => {
  it('shows who you are, in full on request, and where to edit it', async () => {
    panel({ data: { enabled: true, memories: [], profile: 'Their name is Sam. They live in Ohio and like candid feedback.' } });
    expect(screen.getByText('Who you are')).toBeInTheDocument();
    expect(screen.getByText(/backend\/data\/profile.md/)).toBeInTheDocument();
    expect(screen.getByText(/Nothing else yet/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Show' }));
    expect(screen.getByText('Their name is Sam. They live in Ohio and like candid feedback.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Hide' })).toHaveAttribute('aria-expanded', 'true');
  });

  it('shows no profile section without one', () => {
    panel();
    expect(screen.queryByText('Who you are')).not.toBeInTheDocument();
  });
});

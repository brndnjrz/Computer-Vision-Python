import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { useMemories } from './useMemories';

const fact = {
  id: 1,
  kind: 'fact',
  text: 'Their sister is called Ana.',
  source: 'asked',
  pinned: true,
  created_at: '2026-12-27T20:00:00-05:00',
  updated_at: '2026-12-27T20:00:00-05:00',
  last_used_at: null,
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('useMemories', () => {
  it('loads her memories and forgets one', async () => {
    const fetchMock = vi.fn((_url: string, init?: RequestInit) => {
      if (init?.method === 'DELETE') return Promise.resolve(json({ deleted: 1 }));
      return Promise.resolve(json({ enabled: true, memories: fetchMock.mock.calls.length > 2 ? [] : [fact] }));
    });
    vi.stubGlobal('fetch', fetchMock);
    const { result } = renderHook(() => useMemories(60000));
    await waitFor(() => expect(result.current.data?.memories).toHaveLength(1));
    expect(result.current.loading).toBe(false);

    act(() => result.current.forget(1));
    expect(result.current.data?.memories).toEqual([]);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith('/api/memories/1', { method: 'DELETE' }));
  });

  it('reports a backend that is down', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.reject(new TypeError('Failed to fetch'))));
    const { result } = renderHook(() => useMemories(60000));
    await waitFor(() => expect(result.current.error).toBe("Can't reach the backend."));
    expect(result.current.loading).toBe(false);
  });

  it('shows the backend error message', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve(json({ detail: 'Internal server error' }, 500))));
    const { result } = renderHook(() => useMemories(60000));
    await waitFor(() => expect(result.current.error).toBe('Internal server error'));
  });
});

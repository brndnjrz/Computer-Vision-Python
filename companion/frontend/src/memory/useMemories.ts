import { useCallback, useEffect, useRef, useState } from 'react';

import { type MemoriesResponse, forgetEverything, forgetMemory, listMemories } from '../api/memories';

/** She writes memories in the background (after a quiet spell), so the list is checked now and then. */
export const MEMORY_REFRESH_MS = 15000;

export interface MemoriesState {
  data: MemoriesResponse | null;
  loading: boolean;
  error: string | null;
  refresh: () => void;
  forget: (id: number) => void;
  forgetAll: () => void;
}

export function useMemories(refreshMs: number = MEMORY_REFRESH_MS): MemoriesState {
  const [data, setData] = useState<MemoriesResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const alive = useRef(true);

  const refresh = useCallback(() => {
    listMemories()
      .then((next) => {
        if (!alive.current) return;
        setData(next);
        setError(null);
      })
      .catch((err: Error) => alive.current && setError(err.message))
      .finally(() => alive.current && setLoading(false));
  }, []);

  useEffect(() => {
    alive.current = true;
    refresh();
    const timer = setInterval(refresh, refreshMs);
    return () => {
      alive.current = false;
      clearInterval(timer);
    };
  }, [refresh, refreshMs]);

  const forget = useCallback(
    (id: number) => {
      // Gone from the list at once; the next refresh puts it back if the backend kept it.
      setData((current) => current && { ...current, memories: current.memories.filter((m) => m.id !== id) });
      forgetMemory(id)
        .catch((err: Error) => alive.current && setError(err.message))
        .finally(refresh);
    },
    [refresh],
  );

  const forgetAll = useCallback(() => {
    setData((current) => current && { ...current, memories: [] });
    forgetEverything()
      .catch((err: Error) => alive.current && setError(err.message))
      .finally(refresh);
  }, [refresh]);

  return { data, loading, error, refresh, forget, forgetAll };
}

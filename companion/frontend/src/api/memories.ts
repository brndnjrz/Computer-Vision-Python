// Her long-term memory over HTTP (backend main.py /api/memories). The one place the app calls fetch.

export type MemoryKind = 'fact' | 'conversation';

export interface Memory {
  id: number;
  kind: MemoryKind;
  text: string;
  /** asked: you told her to remember it. noticed: she picked it up herself. */
  source: 'asked' | 'noticed';
  pinned: boolean;
  created_at: string;
  updated_at: string;
  last_used_at: string | null;
}

export interface MemoriesResponse {
  enabled: boolean;
  memories: Memory[];
  /** Your profile (backend/data/profile.md) as she reads it, if there is one. */
  profile?: string | null;
}

export class MemoryApiError extends Error {}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new MemoryApiError("Can't reach the backend.");
  }
  if (!response.ok) {
    let detail = `The backend answered ${response.status}.`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === 'string') detail = body.detail;
    } catch {
      // Not JSON: keep the status.
    }
    throw new MemoryApiError(detail);
  }
  return (await response.json()) as T;
}

export function listMemories(): Promise<MemoriesResponse> {
  return call('/api/memories');
}

export function forgetMemory(id: number): Promise<{ deleted: number }> {
  return call(`/api/memories/${id}`, { method: 'DELETE' });
}

export function forgetEverything(): Promise<{ deleted: number }> {
  return call('/api/memories', { method: 'DELETE' });
}

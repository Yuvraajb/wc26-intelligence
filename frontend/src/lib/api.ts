/**
 * Data access layer.
 *
 * Tries the live FastAPI backend first (NEXT_PUBLIC_API_URL); if unreachable,
 * falls back to the static artifact snapshots bundled under /public/data, so
 * the deployed frontend remains a fully navigable demo without a backend.
 */

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

let apiDown = false;

export function apiOffline(): boolean {
  return apiDown;
}

export async function getJson<T>(apiPath: string, fallbackFile?: string): Promise<T> {
  try {
    const res = await fetch(`${API_URL}${apiPath}`, { signal: AbortSignal.timeout(4000) });
    if (!res.ok) throw new Error(`${res.status}`);
    apiDown = false;
    return (await res.json()) as T;
  } catch (err) {
    if (!fallbackFile) throw err;
    apiDown = true;
    const res = await fetch(`/data/${fallbackFile}`);
    if (!res.ok) throw new Error(`fallback ${fallbackFile} missing`);
    return (await res.json()) as T;
  }
}

export async function postJson<T>(apiPath: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_URL}${apiPath}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}));
    throw new Error(
      (detail as { detail?: string }).detail ?? `request failed (${res.status})`,
    );
  }
  return (await res.json()) as T;
}

export const pct = (p: number, digits = 1) => `${(100 * p).toFixed(digits)}%`;

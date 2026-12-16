import type {
  CatalogueSummary,
  CatalogueWithUnits,
  ChoreographyJob,
  DemoInfo,
  GenerationResponse,
  HealthResponse,
  JobSummary,
  ModelInfo,
  StudioSettings,
} from '@/lib/types';

const BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, '') ?? '';

export class ApiError extends Error {
  readonly status: number;
  readonly detail: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

export function apiUrl(path: string): string {
  return `${BASE}${path}`;
}

function errorMessage(payload: unknown, fallback: string): string {
  if (payload && typeof payload === 'object' && 'detail' in payload) {
    const detail = (payload as { detail: unknown }).detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (Array.isArray(detail) && detail.length > 0) {
      const first = detail[0] as { msg?: unknown; loc?: unknown };
      if (typeof first?.msg === 'string') {
        const location = Array.isArray(first.loc) ? first.loc.join('.') : '';
        return location ? `${location}: ${first.msg}` : first.msg;
      }
    }
  }
  return fallback;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), {
      ...init,
      headers: { Accept: 'application/json', ...(init?.headers ?? {}) },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    throw new ApiError('The engine did not respond. Check that the API is running.', 0, error);
  }

  let payload: unknown = null;
  const text = await response.text();
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }

  if (!response.ok) {
    throw new ApiError(
      errorMessage(payload, `The engine returned HTTP ${response.status}.`),
      response.status,
      payload,
    );
  }
  return payload as T;
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health', { signal });
}

export function getCatalogueSummary(signal?: AbortSignal): Promise<CatalogueSummary> {
  return requestJson<CatalogueSummary>('/api/catalogue', { signal });
}

export function getCatalogueUnits(
  includeUnconfirmed: boolean,
  signal?: AbortSignal,
): Promise<CatalogueWithUnits> {
  const query = new URLSearchParams({ include_units: 'true' });
  if (includeUnconfirmed) query.set('include_unconfirmed', 'true');
  return requestJson<CatalogueWithUnits>(`/api/catalogue?${query.toString()}`, { signal });
}

export function getModelInfo(signal?: AbortSignal): Promise<ModelInfo> {
  return requestJson<ModelInfo>('/api/model-info', { signal });
}

export function getDemoInfo(signal?: AbortSignal): Promise<DemoInfo> {
  return requestJson<DemoInfo>('/api/demo-info', { signal });
}

export function getJob(jobId: string, signal?: AbortSignal): Promise<ChoreographyJob> {
  return requestJson<ChoreographyJob>(`/api/choreography/${encodeURIComponent(jobId)}`, { signal });
}

export function realignJob(jobId: string, deltaMs: number, signal?: AbortSignal): Promise<{job_id:string}> {
  return requestJson(`/api/choreography/${encodeURIComponent(jobId)}/realign`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ delta_ms: deltaMs }),
    signal,
  });
}

export function listJobs(limit = 12, signal?: AbortSignal): Promise<JobSummary[]> {
  return requestJson<JobSummary[]>(`/api/jobs?limit=${limit}`, { signal });
}

export async function getDemoFile(): Promise<File> {
  let response: Response;
  try {
    response = await fetch(apiUrl('/api/demo-audio'));
  } catch (error) {
    throw new ApiError('The demo recording could not be reached.', 0, error);
  }
  if (!response.ok) {
    throw new ApiError(
      response.status === 404 ? 'No bundled demo recording is installed.' : 'The demo recording could not be loaded.',
      response.status,
    );
  }
  const blob = await response.blob();
  const type = blob.type || 'audio/mpeg';
  const extension = type.includes('wav') ? 'wav' : 'mp3';
  return new File([blob], `natya-demo.${extension}`, { type });
}

export interface GenerateOptions {
  signal?: AbortSignal;
  onUploadProgress?: (fraction: number) => void;
}

/**
 * Upload and plan a recording. XMLHttpRequest is used instead of fetch because it is the
 * only browser API that exposes real upload progress; analysis progress is indeterminate.
 */
export function generateChoreography(
  file: File,
  settings: StudioSettings,
  options: GenerateOptions = {},
): Promise<GenerationResponse> {
  const { signal, onUploadProgress } = options;
  return new Promise<GenerationResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const abort = () => xhr.abort();
    const cleanup = () => {
      signal?.removeEventListener('abort', abort);
      xhr.upload.onprogress = null;
      xhr.onload = null;
      xhr.onerror = null;
      xhr.onabort = null;
    };

    xhr.open('POST', apiUrl('/api/choreography/generate'));
    xhr.responseType = 'json';
    xhr.timeout = 10 * 60 * 1000;

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onUploadProgress?.(Math.min(1, event.loaded / event.total));
      }
    };

    xhr.onload = () => {
      cleanup();
      const payload = xhr.response as unknown;
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(payload as GenerationResponse);
        return;
      }
      reject(
        new ApiError(
          errorMessage(payload, `The engine returned HTTP ${xhr.status}.`),
          xhr.status,
          payload,
        ),
      );
    };

    xhr.onerror = () => {
      cleanup();
      reject(new ApiError('The upload failed before the engine could respond.', 0));
    };

    xhr.onabort = () => {
      cleanup();
      reject(new DOMException('Generation cancelled.', 'AbortError'));
    };

    xhr.ontimeout = () => {
      cleanup();
      reject(new ApiError('The engine took too long to respond. Try a shorter excerpt.', 0));
    };

    if (signal?.aborted) {
      reject(new DOMException('Generation cancelled.', 'AbortError'));
      return;
    }
    signal?.addEventListener('abort', abort);

    const form = new FormData();
    form.append('file', file, file.name);
    form.append('tala', settings.tala);
    form.append('use_demucs', String(settings.useDemucs));
    form.append('tempo_scale', String(settings.tempoScale));
    form.append('offset_ms', String(settings.offsetMs));
    form.append('fps', String(settings.fps));
    form.append('seed', String(settings.seed));
    form.append('include_unconfirmed', String(settings.includeUnconfirmed));
    form.append('allowed_adavus', settings.allowedAdavus.join(','));
    xhr.send(form);
  });
}

export function sourceMediaUrl(jobId: string): string {
  return apiUrl(`/api/media/${encodeURIComponent(jobId)}/source`);
}

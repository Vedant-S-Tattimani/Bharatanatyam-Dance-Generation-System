import { useCallback, useEffect, useRef, useState } from 'react';
import { getCatalogueSummary, getHealth, getModelInfo } from '@/lib/api';
import type { CatalogueSummary, EngineData, HealthResponse, ModelInfo } from '@/lib/types';

const EMPTY: EngineData = {
  health: null,
  catalogue: null,
  model: null,
  errors: [],
};

let cache: EngineData | null = null;
let inflight: Promise<EngineData> | null = null;

async function loadEngine(): Promise<EngineData> {
  const [health, catalogue, model] = await Promise.allSettled([
    getHealth(),
    getCatalogueSummary(),
    getModelInfo(),
  ]);
  const errors: string[] = [];
  if (health.status === 'rejected') errors.push('Health check unavailable.');
  if (catalogue.status === 'rejected') errors.push('Catalogue summary unavailable.');
  if (model.status === 'rejected') errors.push('Model metadata unavailable.');
  return {
    health: health.status === 'fulfilled' ? health.value : null,
    catalogue: catalogue.status === 'fulfilled' ? catalogue.value : null,
    model: model.status === 'fulfilled' ? model.value : null,
    errors,
  };
}

export interface EngineState extends EngineData {
  loading: boolean;
  online: boolean;
  refresh: () => void;
}

export function useEngine(): EngineState {
  const [data, setData] = useState<EngineData>(cache ?? EMPTY);
  const [loading, setLoading] = useState(cache === null);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    if (cache) return () => {
      alive.current = false;
    };
    if (!inflight) inflight = loadEngine();
    inflight
      .then((result) => {
        cache = result;
        if (alive.current) {
          setData(result);
          setLoading(false);
        }
      })
      .catch(() => {
        if (alive.current) {
          setData({ ...EMPTY, errors: ['The engine is unreachable.'] });
          setLoading(false);
        }
      })
      .finally(() => {
        inflight = null;
      });
    return () => {
      alive.current = false;
    };
  }, []);

  const refresh = useCallback(() => {
    cache = null;
    inflight = null;
    setLoading(true);
    inflight = loadEngine();
    inflight
      .then((result) => {
        cache = result;
        setData(result);
      })
      .catch(() => setData({ ...EMPTY, errors: ['The engine is unreachable.'] }))
      .finally(() => {
        inflight = null;
        setLoading(false);
      });
  }, []);

  return {
    ...data,
    loading,
    online: data.health?.status === 'ok',
    refresh,
  };
}

export type { CatalogueSummary, HealthResponse, ModelInfo };

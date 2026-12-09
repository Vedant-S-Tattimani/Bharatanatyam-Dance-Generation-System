import type { DancerUpdateOptions, MotionFrame } from '@/lib/types';

export interface Dancer3DApi {
  load(options: { mount: HTMLElement }): Promise<{ articulated: boolean; humanMesh: boolean }>;
  update(frame: MotionFrame, options?: DancerUpdateOptions): void;
  resize(width: number, height: number): void;
  setFraming(mode: 'full' | 'upper' | 'wide'): void;
  snapshot(): unknown;
  setVisible(visible: boolean): void;
  dispose(): void;
  resetHandContinuity(): void;
  getCanvas(): HTMLCanvasElement | null;
  readonly ready: boolean;
}

declare const dancer3d: Dancer3DApi;
export default dancer3d;

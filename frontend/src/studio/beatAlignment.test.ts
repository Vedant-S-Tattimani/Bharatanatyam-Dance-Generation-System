import { describe, expect, it } from 'vitest';
import { offsetForPlayhead } from './beatAlignmentMath';

describe('beat alignment playhead cue',()=>{
  const beats = [{time_s:.12},{time_s:.62},{time_s:1.12}];
  it('uses the closest real estimated beat in either direction',()=>{
    expect(offsetForPlayhead(.67,beats)).toBe(50);
    expect(offsetForPlayhead(1.05,beats)).toBe(-70);
    expect(offsetForPlayhead(.62,beats)).toBe(0);
  });
  it('refuses to invent a cue away from the known grid',()=>{
    expect(offsetForPlayhead(1.4,beats)).toBeNull();
    expect(offsetForPlayhead(NaN,beats)).toBeNull();
    expect(offsetForPlayhead(.12,[])).toBeNull();
  });
});

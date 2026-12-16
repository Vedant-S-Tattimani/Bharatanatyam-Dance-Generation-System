import { describe, expect, it } from 'vitest';
import * as T from 'three';
import { limitedSegment, missingHandRelease, poseRotationStep, readFacialCapture, readHandCapture } from './liveTrackingQuality';

describe('retarget tracking guardrails', () => {
  it('distinguishes a usable palm from a collapsed or incomplete capture', () => {
    const p=Array.from({length:21},()=>[0,0,0]);
    p[5]=[-.28,-.60,.05]; p[9]=[0,-.82,.08]; p[17]=[.28,-.56,.04];
    const capture=readHandCapture(p,.68);
    expect(capture?.palmLength).toBeGreaterThan(.80);
    p[17]=p[5]!;
    expect(readHandCapture(p,.68)).toBeNull();
  });
  it('rejects collapsed finger bones and caps measured reversals without collapsing the segment', () => {
    const old=new T.Vector3(0,1,0);
    expect(limitedSegment(old,new T.Vector3(.001,0,0),.08,1.9)).toBeNull();
    const bounded=limitedSegment(old,new T.Vector3(0,-.025,0),.08,1.9)!;
    expect(old.angleTo(bounded)).toBeCloseTo(1.9,5);
    expect(bounded.length()).toBeCloseTo(1,5);
  });
  it('holds a tracking dropout before progressively releasing, and caps single-frame snaps in playback', () => {
    expect(missingHandRelease(.12)).toBe(0);
    expect(missingHandRelease(.24)).toBeGreaterThan(0);
    expect(missingHandRelease(.24)).toBeLessThan(.5);
    expect(missingHandRelease(.47)).toBe(1);
    const q0=new T.Quaternion(), q1=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),Math.PI);
    expect(q0.angleTo(poseRotationStep(q0,q1,1/60,15,.04,false))).toBeLessThan(.251);
    expect(q1.angleTo(poseRotationStep(q0,q1,1/60,15,.04,true))).toBe(0);
  });
  it('uses eyelid squint, jaw close and limited independent brow intensity from the actual capture', () => {
    const f=Array.from({length:52},()=>0);
    f[18]=1; f[21]=1; f[2]=1; f[3]=1; f[1]=1; f[24]=.40; f[26]=.9;
    const result=readFacialCapture(f,null).channels;
    expect(result.NR_Blink_L).toBeCloseTo(.28);
    expect(result.NR_Blink_R).toBe(0);
    expect(result.NR_Brow_L).toBeCloseTo(.83);
    expect(result.NR_Brow_R).toBe(0);
    expect(result.NR_Jaw).toBe(0);
  });
  it('preserves separate eyelid cues, derives measured gaze and refuses incomplete expression capture', () => {
    const f=Array.from({length:52},()=>0);
    f[8]=.91;f[9]=.26;f[14]=.68;f[13]=.50;f[16]=.30;f[17]=.32;
    const result=readFacialCapture(f,null);
    expect(result.channels.NR_Blink_L).toBeCloseTo(.9154, 4);
    expect(result.channels.NR_Blink_R).toBeCloseTo(.3044, 4);
    expect(result.gazeX).toBeCloseTo(.59);
    expect(result.gazeY).toBeCloseTo(.31);
    f[50]=NaN;
    expect(readFacialCapture(f,[0,0,0,.31,0,-.4,.2]).signal).toBe('recorded-summary');
    expect(readFacialCapture(f,null).signal).toBe('missing');
  });
});

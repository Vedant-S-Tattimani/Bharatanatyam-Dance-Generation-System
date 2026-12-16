import { describe, expect, it } from 'vitest';
import * as T from 'three';
import { HandJointTracking, limitedFingerHinge, limitedSegment, missingHandRelease, poseRotationStep, readFacialCapture, readHandCapture, stepTrackedGaze } from './liveTrackingQuality';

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
  it('constrains extreme sideways motion of middle and tip joints without flattening ordinary flexion', () => {
    const preceding=new T.Vector3(0,1,0), across=new T.Vector3(1,0,0);
    const noisy=new T.Vector3(.8,.2,.42).normalize();
    const tip=limitedFingerHinge(preceding,noisy,across,'tip');
    expect(tip.x).toBeCloseTo(.17,5);
    expect(tip.length()).toBeCloseTo(1,5);
    expect(tip.z).toBeGreaterThan(.80);
    const valid=new T.Vector3(.1,.72,.68).normalize();
    expect(limitedFingerHinge(preceding,valid,across,'middle')).toBe(valid);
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
  it('reacquires an occluded joint from the pose actually on screen, not the stale measured angle', () => {
    const joint=new HandJointTracking();
    const neutral=new T.Quaternion();
    const tracked=new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),1.2);
    const along=(target:T.Quaternion|null,time:number,snap=false)=>
      joint.step(target,neutral,time,1/60,17,.032,snap);
    expect(along(tracked,0,true).angleTo(tracked)).toBeCloseTo(0,6);
    expect(along(null,.12).angleTo(tracked)).toBeCloseTo(0,6);
    const partlyReleased=along(null,.30);
    expect(partlyReleased.angleTo(tracked)).toBeGreaterThan(.45);
    const shown=along(null,.48);
    expect(shown.angleTo(neutral)).toBeCloseTo(0,6);
    const relocked=along(tracked,.48+1/60);
    expect(shown.angleTo(relocked)).toBeGreaterThan(0);
    expect(shown.angleTo(relocked)).toBeLessThanOrEqual(17/60+1e-6);
    expect(relocked.angleTo(tracked)).toBeGreaterThan(.9);
    expect(along(null,4,true).angleTo(neutral)).toBeCloseTo(0,6);
  });
  it('keeps two joints independent through staggered tracking loss', () => {
    const left=new HandJointTracking(), right=new HandJointTracking(), neutral=new T.Quaternion();
    const turn=new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),.8);
    left.step(turn,neutral,0,1/60,17,.032,true);
    right.step(turn,neutral,0,1/60,17,.032,true);
    right.step(turn,neutral,.45,1/60,17,.032,false);
    expect(left.step(null,neutral,.5,1/60,17,.032,false).angleTo(neutral)).toBeCloseTo(0,6);
    expect(right.step(null,neutral,.5,1/60,17,.032,false).angleTo(turn)).toBeCloseTo(0,6);
  });
  it('holds gaze through a blink and neutralizes a prolonged absence without snapping', () => {
    const clear={gazeX:.8,gazeY:-.20,gazeConfidence:1};
    const noise={gazeX:-1,gazeY:1,gazeConfidence:0};
    const empty={x:0,y:0,lastSeen:-Infinity};
    const on=stepTrackedGaze(empty,clear,0,1/60,true);
    expect(on.x).toBeGreaterThan(.70);
    expect(stepTrackedGaze(on,noise,.1,1/60,false)).toEqual(on);
    const centered=stepTrackedGaze(on,noise,.2,1/60,false);
    expect(centered.x).toBeGreaterThan(0);
    expect(centered.x).toBeLessThan(on.x);
    expect(stepTrackedGaze(on,noise,4,1/60,true)).toEqual(empty);
  });
  it('ignores small gaze noise and advances a clear recorded eye shift comparably at 30 and 60 fps', () => {
    const empty={x:0,y:0,lastSeen:-Infinity};
    const signal={gazeX:.65,gazeY:.035,gazeConfidence:1};
    const atRate=(fps:number)=>{
      let state=empty;
      for(let n=1;n<=fps/5;n++) state=stepTrackedGaze(state,signal,n/fps,1/fps,false);
      return state;
    };
    expect(atRate(60).y).toBe(0);
    expect(atRate(60).x).toBeCloseTo(atRate(30).x,4);
    expect(atRate(60).x).toBeGreaterThan(.55);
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
    expect(result.gazeX).toBeCloseTo(.50);
    expect(result.gazeY).toBeCloseTo(.32);
    expect(result.gazeConfidence).toBe(1);
    f[9]=.98;
    expect(readFacialCapture(f,null).gazeConfidence).toBe(0);
    f[50]=NaN;
    expect(readFacialCapture(f,[0,0,0,.31,0,-.4,.2]).signal).toBe('recorded-summary');
    expect(readFacialCapture(f,null).signal).toBe('missing');
  });
});

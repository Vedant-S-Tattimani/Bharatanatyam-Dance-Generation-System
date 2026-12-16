import { describe, it, expect } from 'vitest';
import * as T from 'three';
import { bodyLandmarks, limbBasis, targetTwoBone } from './liveHumanRetarget';
import type { MotionFrame } from '@/lib/types';
describe('live dancer retarget', () => {
  it('reaches the target without changing either bone length', () => {
    const root=new T.Vector3(0,.82,0), ankle=new T.Vector3(.25,.08,.08);
    const fit=targetTwoBone(root,ankle,new T.Vector3(.4,.05,1),.402,.393);
    expect(fit.joint.distanceTo(root)).toBeCloseTo(.402,5);
    expect(fit.end.distanceTo(fit.joint)).toBeCloseTo(.393,5);
    expect(fit.end.distanceTo(ankle)).toBeLessThan(1e-5);
    expect(fit.joint.z).toBeGreaterThan(ankle.z);
  });
  it('stays finite and inside reach even when the knee direction is parallel', () => {
    const fit=targetTwoBone(new T.Vector3(),new T.Vector3(0,-2,0),new T.Vector3(0,-1,0),.42,.37);
    expect(fit.end.length()).toBeCloseTo(.788,5);
    expect(fit.joint.toArray().every(Number.isFinite)).toBe(true);
    expect(limbBasis(new T.Vector3(1,0,0),new T.Vector3(1,0,0))?.length()).toBeCloseTo(1);
  });
  it('converts the recorded axes and refuses malformed landmarks', () => {
    const frame = {t:2,travel_x:.5,jump_y:.1,pose_world:Array.from({length:33},()=>[0,0,0])} as MotionFrame;
    frame.pose_world[0]=[.4,-1.4,.5];
    const p=bodyLandmarks(frame);
    expect(p?.coords[0]?.x).toBeCloseTo(.184);
    expect(p?.coords[0]?.y).toBeCloseTo(.69);
    expect(p?.coords[0]?.z).toBeCloseTo(-.23);
    expect(p?.travel).toBeCloseTo(.23);
    frame.pose_world[30]=[NaN,0,0];
    expect(bodyLandmarks(frame)).toBeNull();
  });
});

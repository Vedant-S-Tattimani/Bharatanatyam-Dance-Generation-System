import { describe, expect, it } from 'vitest';
import { minimumHandViewDistance } from './handsCamera';

describe('hands and expression framing',()=>{
  it('accounts for outstretched arms, depth, and portrait sizing',()=>{
    const points=[{x:-.84,y:1.2,z:.19},{x:.76,y:1.45,z:.13},{x:0,y:1.69,z:.10}];
    const landscape=minimumHandViewDistance(points,0,1.19,1.8,34);
    expect(landscape).toBeGreaterThan(1.85);
    expect(landscape).toBeLessThan(2.45);
    const portrait=minimumHandViewDistance(points,0,1.19,.80,34);
    expect(portrait).toBeGreaterThan(4);
    const tan=Math.tan(34*Math.PI/360);
    for(const [aspect,distance] of [[1.8,landscape],[.80,portrait]] as const){
      for(const point of points){
        expect((Math.abs(point.x)+.085)/((distance-point.z)*tan*aspect)).toBeLessThanOrEqual(.900001);
        expect((Math.abs(point.y-1.19)+.085)/((distance-point.z)*tan)).toBeLessThanOrEqual(.880001);
      }
    }
  });
  it('keeps a useful close-up when the pose fits and ignores invalid samples',()=>{
    expect(minimumHandViewDistance([{x:0,y:1.3,z:.09},{x:NaN,y:1,z:1}],0,1.18,1.8,34)).toBeCloseTo(1.66);
  });
});

/** Conservative fixed-axis perspective framing for the live rig's close-up.
 * Coordinates stay in metres; padding accounts for tips beyond the distal bone. */
export function minimumHandViewDistance(
  samples: readonly Readonly<{x:number;y:number;z:number}>[],
  centerX: number, centerY: number, aspect: number, verticalFovDeg: number,
) {
  const tanHalfFov=Math.tan(verticalFovDeg*Math.PI/360);
  const horizontal=Math.max(.15,aspect)*tanHalfFov*.90;
  const vertical=tanHalfFov*.88;
  let depth=1.66;
  for (const point of samples) {
    if (![point.x,point.y,point.z].every(Number.isFinite)) continue;
    depth=Math.max(depth,
      point.z+(Math.abs(point.x-centerX)+.085)/horizontal,
      point.z+(Math.abs(point.y-centerY)+.085)/vertical,
    );
  }
  return depth;
}

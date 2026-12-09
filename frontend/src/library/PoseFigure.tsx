import { useId } from 'react';

interface PoseFigureProps {
  pose: number[][];
  tone?: 'bronze' | 'muted' | 'light';
  label?: string;
  className?: string;
}

const CONNECTIONS: Array<[number, number]> = [
  [0, 1],
  [0, 2],
  [2, 4],
  [1, 3],
  [3, 5],
  [0, 6],
  [1, 7],
  [6, 7],
  [6, 8],
  [8, 10],
  [7, 9],
  [9, 11],
];

const JOINT_RADII: Record<number, number> = {
  0: 2.5,
  1: 2.5,
  2: 1.9,
  3: 1.9,
  4: 2.3,
  5: 2.3,
  6: 2.5,
  7: 2.5,
  8: 1.9,
  9: 1.9,
  10: 2.2,
  11: 2.2,
};

const X_MIN = -1.6;
const X_MAX = 1.6;
const Y_MIN = -2;
const Y_MAX = 1.75;
const WIDTH = 120;
const HEIGHT = 156;

function project(point: number[] | undefined): [number, number] | null {
  if (!point || point.length < 2) return null;
  const x = Number(point[0]);
  const y = Number(point[1]);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  const scale = Math.min((WIDTH - 16) / (X_MAX - X_MIN), (HEIGHT - 18) / (Y_MAX - Y_MIN));
  const drawWidth = (X_MAX - X_MIN) * scale;
  const drawHeight = (Y_MAX - Y_MIN) * scale;
  return [
    (WIDTH - drawWidth) / 2 + (x - X_MIN) * scale,
    (HEIGHT - drawHeight) / 2 + (y - Y_MIN) * scale,
  ];
}

export function PoseFigure({ pose, tone = 'bronze', label = 'Recorded boundary pose', className = '' }: PoseFigureProps) {
  const descriptionId = useId();
  const points = pose.map(project);
  const hipMid = points[6] && points[7]
    ? [(points[6]![0] + points[7]![0]) / 2, (points[6]![1] + points[7]![1]) / 2]
    : null;

  return (
    <svg
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      className={`pose-figure pose-figure--${tone} ${className}`.trim()}
      role="img"
      aria-label={label}
      aria-describedby={descriptionId}
    >
      <desc id={descriptionId}>
        A diagram of the twelve principal joints recorded at this phrase boundary: shoulders,
        elbows, wrists, hips, knees, and ankles.
      </desc>
      {points[0] && points[1] && points[6] && points[7] && (
        <polygon
          points={[points[0], points[1], points[7], points[6]]
            .map((point) => point!.join(','))
            .join(' ')}
          className="pose-figure__torso"
        />
      )}
      {CONNECTIONS.map(([a, b]) => {
        const start = points[a];
        const end = points[b];
        if (!start || !end) return null;
        return (
          <line
            key={`${a}-${b}`}
            x1={start[0]}
            y1={start[1]}
            x2={end[0]}
            y2={end[1]}
            className="pose-figure__bone"
          />
        );
      })}
      {hipMid && <circle cx={hipMid[0]} cy={hipMid[1]} r={1.3} className="pose-figure__center" />}
      {points.map((point, index) => {
        if (!point) return null;
        return (
          <circle
            key={index}
            cx={point[0]}
            cy={point[1]}
            r={JOINT_RADII[index] ?? 1.6}
            className="pose-figure__joint"
          />
        );
      })}
    </svg>
  );
}

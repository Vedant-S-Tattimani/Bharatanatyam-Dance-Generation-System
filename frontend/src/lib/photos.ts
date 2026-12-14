import type { PhotoCredit } from '@/lib/types';
import raw from '../photos.json';

interface RawPhoto extends Omit<PhotoCredit, 'licenseUrl'> {
  url: string;
  license_url: string;
}

const records = raw as RawPhoto[];

export const photos: PhotoCredit[] = records.map((record) => ({
  file: record.file,
  title: record.title,
  alt: record.alt,
  caption: record.caption,
  artist: record.artist,
  license: record.license,
  licenseUrl: record.license_url,
  source: record.source,
  width: record.width,
  height: record.height,
}));

function requirePhoto(file: string): PhotoCredit {
  const photo = photos.find((candidate) => candidate.file === file);
  if (!photo) throw new Error(`Missing photo record: ${file}`);
  return photo;
}

export const heroPhoto = requirePhoto('hero-amrutha.jpg');
export const shivaPhoto = requirePhoto('shiva-pose.jpg');
export const performanceOnePhoto = requirePhoto('performance-01.jpg');
export const performanceTwoPhoto = requirePhoto('performance-02.jpg');
export const ensemblePhoto = requirePhoto('ensemble.jpg');
export const anweshaPhoto = requirePhoto('anwesha-das.jpg');
export const khajurahoPhoto = requirePhoto('khajuraho.jpg');
export const aboutPhoto = requirePhoto('about-performance.jpg');

export function photoSrc(photo: PhotoCredit): string {
  return `/photos/${photo.file}`;
}

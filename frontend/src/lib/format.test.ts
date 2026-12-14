import { describe, expect, it } from 'vitest';
import {
  clamp,
  errorMessage,
  formatBytes,
  formatDecimal,
  formatPercent,
  formatTime,
  formatTimecode,
  pluralise,
  prettyAdavu,
  prettyLabel,
  titleCase,
} from './format';

describe('time and number formatting', () => {
  it('formats minutes and seconds without negative values', () => {
    expect(formatTime(0)).toBe('0:00');
    expect(formatTime(9.9)).toBe('0:09');
    expect(formatTime(75.4)).toBe('1:15');
    expect(formatTime(-3)).toBe('0:00');
    expect(formatTime(Number.NaN)).toBe('0:00');
  });

  it('formats transport timecode with centiseconds', () => {
    expect(formatTimecode(0)).toBe('0:00.00');
    expect(formatTimecode(61.25)).toBe('1:01.25');
    expect(formatTimecode(Number.POSITIVE_INFINITY)).toBe('0:00.00');
  });

  it('formats byte sizes with sensible precision', () => {
    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(1536)).toBe('1.5 KB');
    expect(formatBytes(12 * 1024 * 1024)).toBe('12 MB');
  });

  it('marks unavailable quantitative values with an em dash', () => {
    expect(formatPercent(0.7026)).toBe('70.3%');
    expect(formatPercent(null)).toBe('—');
    expect(formatDecimal(0.9716)).toBe('0.97');
    expect(formatDecimal(undefined)).toBe('—');
    expect(formatDecimal(Number.NaN)).toBe('—');
  });

  it('clamps and pluralises', () => {
    expect(clamp(4, 0, 1)).toBe(1);
    expect(clamp(-1, 0, 1)).toBe(0);
    expect(pluralise(1, 'unit')).toBe('1 unit');
    expect(pluralise(582, 'unit')).toMatch(/582 units/);
  });
});

describe('catalogue labels', () => {
  it('splits adavu names without dropping the stem', () => {
    expect(prettyAdavu('ThaiyaThaihiAdavu')).toBe('Thaiya Thaihi');
    expect(prettyAdavu('Nattadavu')).toBe('Nattadavu');
    expect(prettyAdavu('Thattadavu')).toBe('Thattadavu');
    expect(prettyAdavu('')).toBe('Unnamed phrase');
  });

  it('turns annotation keys into readable labels', () => {
    expect(prettyLabel('Katakamukha_1')).toBe('Katakamukha 1');
    expect(titleCase('misra_chapu')).toBe('Misra Chapu');
  });
});

describe('errorMessage', () => {
  it('prefers real error text and always returns a sentence', () => {
    expect(errorMessage(new Error('GPU unavailable'))).toBe('GPU unavailable');
    expect(errorMessage('Upload failed')).toBe('Upload failed');
    expect(errorMessage(undefined)).toBe('Something went wrong. Please try again.');
    expect(errorMessage({})).toBe('Something went wrong. Please try again.');
  });
});

import React from 'react';
import { render, screen } from '@testing-library/react';
import { DetectorStatus } from './DetectorStatus';

it.each([
  ['standard', 'Signed 2σ fallback'],
  ['conformal', 'Adaptive fallback'],
])('identifies the fallback for %s without reporting nominal coverage', (intervalMode, message) => {
  const alert4ml = {
    algorithm: 'forecast',
    readiness: 'ready',
    points: 24,
    validPoints: 24,
    forecast: {
      intervalMode,
      historyPoints: 168,
      usableHistory: 168,
      periodPairs: [],
      conformal: { fallback: true, coverage: 0.95 },
    },
  };
  const series = [{ refId: 'A', fields: [], length: 24, meta: { custom: { alert4ml } } }];
  render(<DetectorStatus series={series} refId="A" detector="forecast" />);
  const status = screen.getByRole('status').textContent;
  expect(status).toContain(message);
  expect(status).not.toContain('target coverage');
});

it('explains when a configured period has no finite training pairs', () => {
  const alert4ml = {
    algorithm: 'forecast',
    readiness: 'ready',
    points: 2,
    validPoints: 2,
    forecast: {
      historyPoints: 2016,
      usableHistory: 2016,
      periodPairs: [
        [288, 1728],
        [2016, 0],
      ],
    },
  };
  const series = [{ refId: 'A', fields: [], length: 2, meta: { custom: { alert4ml } } }];
  render(<DetectorStatus series={series} refId="A" detector="forecast" />);
  const status = screen.getByRole('status').textContent;
  expect(status).toContain('lag 2016 skipped');
  expect(status).toContain('lag 288 · 1728 training pairs');
});

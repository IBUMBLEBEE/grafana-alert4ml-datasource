import React from 'react';
import { render, screen } from '@testing-library/react';
import { DetectorStatus } from './DetectorStatus';

it.each([60, 12])(
  'separates timeStack display density from detection with %i observed intervals',
  (observedIntervals) => {
    const alert4ml = {
      algorithm: 'dynamics',
      readiness: 'ready',
      points: 60,
      validPoints: observedIntervals,
      detectIntervalMs: 60000,
      displayIntervalMs: 300000,
      displayPoints: 12,
      anomalyPoints: 0,
      observedIntervals,
      expectedIntervals: 60,
    };
    const series = [{ refId: 'A', fields: [], length: 12, meta: { custom: { alert4ml } } }];
    render(<DetectorStatus series={series} refId="A" detector="dynamics" />);
    const status = screen.getByRole('status').textContent;
    expect(status).toContain('Detect 1m · Display 5m · 12 displayed points · 0 raw anomaly points');
    if (observedIntervals < 60) {
      expect(status).toContain('12/60 intervals with data · Check source resolution or gaps');
    } else {
      expect(status).not.toContain('Check source');
    }
  }
);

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

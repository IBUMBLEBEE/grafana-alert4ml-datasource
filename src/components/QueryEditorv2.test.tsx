import React, { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { CoreApp } from '@grafana/data';
import { Alert4MLQuery, DEFAULT_ALERT4ML_QUERY, DEFAULT_KMEANS_PARAMS, DEFAULT_DYNAMICS_PARAMS } from '../types';
import { EditorProps, QueryEditorv2 } from './QueryEditorv2';
import { normalizeQuery } from './queryDefaults';

jest.mock('@grafana/runtime', () => ({
  getDataSourceSrv: () => ({ getList: () => [] }),
  getTemplateSrv: () => ({ replace: () => 'dashboard' }),
}));
jest.mock('@grafana/ui', () => ({
  Stack: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  InlineField: ({ label, children }: React.PropsWithChildren<{ label: string }>) => (
    <label>
      {label}
      {children}
    </label>
  ),
  Combobox: ({
    options,
    value,
    onChange,
  }: {
    options: Array<{ value: string; label: string }>;
    value: string;
    onChange: (option: unknown) => void;
  }) => (
    <select value={value ?? ''} onChange={(e) => onChange(options.find((o) => String(o.value) === e.target.value))}>
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  ),
  Collapse: () => null,
  Alert: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  Button: 'button',
  Input: 'input',
}));

function mount(saved: Alert4MLQuery, data?: EditorProps['data']) {
  const onRunQuery = jest.fn();
  const changed = jest.fn();
  function Panel() {
    const [query, setQuery] = useState(saved);
    const props: EditorProps = {
      datasource: {} as EditorProps['datasource'],
      query,
      data,
      app: CoreApp.Dashboard,
      onRunQuery,
      onChange: (next: Alert4MLQuery) => {
        changed(next);
        setQuery(next);
      },
    };
    return <QueryEditorv2 {...props} />;
  }
  const view = render(<Panel />);
  return { ...view, changed, onRunQuery, last: () => changed.mock.calls[changed.mock.calls.length - 1][0] };
}

beforeEach(() => {
  jest.useFakeTimers();
});
afterEach(() => {
  jest.useRealTimers();
});

it('fills missing settings according to the saved detector', () => {
  expect(normalizeQuery({ detectType: 'dynamics' } as Alert4MLQuery)).toMatchObject({
    supportDetect: 'baseline',
    hyperParams: DEFAULT_DYNAMICS_PARAMS,
    detectIntervalMs: 60_000,
  });
});

it('keeps model parameters, custom history and interval through a round trip and debounces runs', () => {
  const saved = {
    ...DEFAULT_ALERT4ML_QUERY,
    historyTimeRange: { durationMs: 1234567 },
    hyperParams: { ...DEFAULT_KMEANS_PARAMS, seed: 987 },
    detectIntervalMs: 300000,
  };
  const { changed, onRunQuery, last, unmount } = mount(saved);
  expect(changed).toHaveBeenCalledTimes(1);
  fireEvent.change(screen.getByLabelText('Support Detect'), { target: { value: 'baseline' } });
  expect(last()).toMatchObject({
    detectType: 'dynamics',
    hyperParams: DEFAULT_DYNAMICS_PARAMS,
    detectIntervalMs: 60_000,
  });
  fireEvent.change(screen.getByLabelText('Support Detect'), { target: { value: 'machine_learning' } });
  expect(last()).toMatchObject({ ...saved, uniqueKeys: { dashboardUid: 'dashboard', seriesRefId: saved.refId } });
  jest.advanceTimersByTime(200);
  expect(onRunQuery).toHaveBeenCalledTimes(1);
  fireEvent.change(screen.getByLabelText('Detect Types'), { target: { value: 'forecast' } });
  unmount();
  jest.advanceTimersByTime(200);
  expect(onRunQuery).toHaveBeenCalledTimes(1);
});

it('preserves saved Funnel targets and legacy output until an explicit change', () => {
  const targets = [{ refId: 'A' }];
  const { last } = mount({
    ...DEFAULT_ALERT4ML_QUERY,
    detectType: 'funnel',
    targets,
    outputMode: undefined,
    showAnomalyPoints: true,
    detectIntervalMs: 300000,
    seriesLabel: 'cpu',
  });
  expect(last()).toMatchObject({ detectType: 'funnel', showAnomalyPoints: true, targets });
  fireEvent.click(screen.getByText('Migrate to K-means'));
  expect(last()).toMatchObject({
    detectType: 'kmeans',
    detectIntervalMs: 60000,
    hyperParams: DEFAULT_KMEANS_PARAMS,
    targets,
    seriesLabel: 'cpu',
    showAnomalyPoints: true,
  });
  fireEvent.change(screen.getByLabelText('Output'), { target: { value: 'alert_signal' } });
  expect(last()).toMatchObject({ outputMode: 'alert_signal', showAnomalyPoints: false });
});

it('shows the extended lookback without replacing the saved history', () => {
  const { last } = mount({
    ...DEFAULT_ALERT4ML_QUERY,
    hyperParams: { ...DEFAULT_KMEANS_PARAMS, v2: { profile: 'seasonal' } },
  });
  expect(screen.getByRole('status').textContent).toContain('84 h');
  expect(last().historyTimeRange.durationMs).toBe(60 * 3600_000);
});

it('keeps scrape overrides independent from the detector step and supports returning to auto', () => {
  const { last } = mount({
    ...DEFAULT_ALERT4ML_QUERY,
    targets: [{ refId: 'A', datasource: { type: 'prometheus', uid: 'prom' } }],
  });
  const field = screen.getByLabelText('Scrape interval');
  fireEvent.change(field, { target: { value: '15000' } });
  expect(last()).toMatchObject({ scrapeIntervalMs: 15000, detectIntervalMs: 60000 });
  fireEvent.change(field, { target: { value: '0' } });
  expect(last().scrapeIntervalMs).toBeUndefined();
});

it('shows model readiness and the first valid raw point for this query only', () => {
  const frame = (refId: string) => ({
    refId,
    name: refId,
    meta: {
      custom: {
        alert4ml: {
          algorithm: 'kmeans',
          readiness: 'partial_ready',
          activeModels: 12,
          requiredModels: 18,
          points: 12,
          validPoints: 6,
          firstValidMs: 300000,
        },
      },
    },
  });
  mount({ ...DEFAULT_ALERT4ML_QUERY, refId: 'A' }, {
    series: [frame('A'), frame('B')],
  } as unknown as EditorProps['data']);
  const status = screen.getByRole('status').textContent;
  expect(status).toContain('partial ready · 12/18 models · 6/12 valid points');
  expect(status).toContain('1970-01-01T00:05:00.000Z');
  expect(status).not.toContain('more series');
});

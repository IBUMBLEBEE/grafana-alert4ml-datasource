import React, { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { CoreApp } from '@grafana/data';
import {
  Alert4MLQuery,
  DEFAULT_ALERT4ML_QUERY,
  DEFAULT_KMEANS_PARAMS,
  DEFAULT_DYNAMICS_PARAMS,
  LEGACY_DYNAMICS_PARAMS,
  DynamicsParams,
} from '../types';
import { EditorProps, QueryEditorv2 } from './QueryEditorv2';
import { Dynamics } from './Dynamics';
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
    hyperParams: LEGACY_DYNAMICS_PARAMS,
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
  expect(screen.getByRole('option', { name: 'Baseline (Alpha)' })).toHaveValue('baseline');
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

it('preserves hourly settings while opting into an exact Graphite stack', () => {
  const saved = { trend: 'daily', periodDays: 14, transitionMinutes: 5, stdDevMultiplier: 3 };
  const change = jest.fn();
  function Panel() {
    const [params, setParams] = useState<DynamicsParams>(saved);
    return (
      <Dynamics
        params={params}
        historyDurationMs={7 * 86400000}
        detectIntervalMs={60000}
        onParamsChange={(p) => {
          setParams(p);
          change(p);
        }}
      />
    );
  }
  render(<Panel />);
  const edit = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } });
  expect(screen.getByLabelText('Trend')).toHaveValue('daily');
  expect(screen.getByRole('option', { name: 'Graphite timeStack (Alpha)' })).toHaveValue('timeStack');
  edit('Baseline method', 'timeStack');
  expect(screen.queryByLabelText('Transition Minutes')).toBeNull();
  expect(screen.getByText('aggregate(timeStack(series, "1d", 1, 8), "median", 0)')).toBeInTheDocument();
  const original = change.mock.calls[change.mock.calls.length - 1][0];
  expect(screen.getByLabelText('Repeated spikes')).toHaveValue('off');
  edit('Repeated spikes', 'limit');
  expect(change).toHaveBeenLastCalledWith({
    ...original,
    timeStack: { ...original.timeStack, limitRepeatedSpikes: true },
  });
  expect(screen.getByRole('status')).toHaveTextContent('final interval can narrow');
  edit('Shift count', '6');
  expect(screen.getByText(/Repeated spike protection is inactive/)).toBeInTheDocument();
  edit('Shift count', '7');
  edit('Repeated spikes', 'off');
  expect(change).toHaveBeenLastCalledWith(original);
  expect(screen.getByLabelText('Sustained shift')).toHaveValue('off');
  edit('Sustained shift', 'high');
  expect(change).toHaveBeenLastCalledWith({
    ...original,
    timeStack: { ...original.timeStack, protectLevelShift: 'high' },
  });
  expect(screen.getByText(/History automatically extends/)).toHaveTextContent('49 days');
  expect(screen.getByText(/Protection needs 14 stable days/)).toHaveTextContent('35 days old');
  expect(screen.getByText(/Protection needs 14 stable days/)).toHaveTextContent('two days of confirmation');
  expect(screen.queryByText(/aggregate\(timeStack/)).toBeNull();
  edit('Sustained shift', 'low');
  edit('Operating minimum', '0');
  expect(screen.getByText(/Sustained shift protection is inactive/)).toBeInTheDocument();
  edit('Operating minimum', '');
  expect(screen.getByLabelText('Sustained shift')).toHaveValue('low');
  edit('Sustained shift', 'off');
  expect(change).toHaveBeenLastCalledWith(original);
  edit('Time shift', '7d');
  edit('Shift count', '4');
  expect(screen.getByRole('status')).toHaveTextContent('28 days');
  edit('First shift', '2');
  edit('Aggregation', 'average');
  edit('xFilesFactor', '0.75');
  expect(change).toHaveBeenLastCalledWith({
    ...saved,
    timeStack: {
      timeShiftUnit: '7d',
      timeShiftStart: 2,
      timeShiftEnd: 6,
      aggregate: 'average',
      xFilesFactor: 0.75,
    },
  });
  const symmetric = change.mock.calls[change.mock.calls.length - 1][0];
  expect(screen.getByLabelText('Timestamp matching')).toHaveValue('exact');
  edit('Timestamp matching', 'interval');
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: { ...symmetric.timeStack, alignToInterval: true },
  });
  expect(screen.queryByText(/aggregate\(timeStack/)).toBeNull();
  expect(screen.getByText(/Empty intervals stay missing/)).toBeInTheDocument();
  edit('Timestamp matching', 'exact');
  expect(change).toHaveBeenLastCalledWith(symmetric);
  edit('Operating minimum', '0');
  edit('Operating maximum', '95');
  edit('Reserve shifts', '2');
  expect(screen.getByRole('status')).toHaveTextContent('49 days');
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: { ...symmetric.timeStack, historyGuard: { min: 0, max: 95, reserveShifts: 2 } },
  });
  edit('Operating minimum', '97');
  expect(screen.getByRole('alert')).toHaveTextContent('Operating minimum');
  edit('Operating minimum', '');
  edit('Operating maximum', '');
  expect(screen.queryByLabelText('Reserve shifts')).toBeNull();
  expect(change).toHaveBeenLastCalledWith(symmetric);
  expect(screen.queryByLabelText('Target coverage')).toBeNull();
  edit('Interval method', 'residual');
  expect(screen.getByLabelText('Target coverage')).toHaveValue('0.98');
  expect(screen.getByText(/Fewer than 100 valid historical errors/)).toBeInTheDocument();
  edit('Target coverage', '0.95');
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: { ...symmetric.timeStack, residualCoverage: 0.95 },
  });
  expect(screen.getByLabelText('Event handling')).toHaveValue('point');
  edit('Event handling', 'adaptive');
  expect(screen.getByRole('alert')).toHaveTextContent('stop alerting after six hours');
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: { ...symmetric.timeStack, residualCoverage: 0.95, adaptHighLevel: true },
  });
  edit('Event handling', 'breakout');
  expect(screen.getByText(/Increase Shift count/)).toBeInTheDocument();
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: { ...symmetric.timeStack, residualCoverage: 0.95, adaptHighLevel: true, earlyBreakout: true },
  });
  edit('Event handling', 'adaptive');
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: { ...symmetric.timeStack, residualCoverage: 0.95, adaptHighLevel: true },
  });
  edit('Event handling', 'breakout');
  edit('Event handling', 'reduce');
  expect(screen.getByRole('alert')).toHaveTextContent('Only existing pointwise alerts');
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: { ...symmetric.timeStack, residualCoverage: 0.95, adaptHighLevel: true, reduceOnly: true },
  });
  edit('Event handling', 'confirm');
  expect(screen.getByLabelText('Event handling')).toHaveValue('confirm');
  expect(screen.getByText(/Ten consecutive deviations/)).toBeInTheDocument();
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: {
      ...symmetric.timeStack,
      residualCoverage: 0.95,
      adaptHighLevel: true,
      reduceOnly: true,
      confirmBias: true,
    },
  });
  edit('Event handling', 'point');
  expect(screen.queryByText(/Ten consecutive deviations/)).toBeNull();
  expect(change).toHaveBeenLastCalledWith({
    ...symmetric,
    timeStack: { ...symmetric.timeStack, residualCoverage: 0.95 },
  });
  edit('Event handling', 'confirm');
  edit('Interval method', 'symmetric');
  expect(screen.queryByLabelText('Event handling')).toBeNull();
  expect(change).toHaveBeenLastCalledWith(symmetric);
  edit('Baseline method', 'legacy');
  expect(change).toHaveBeenLastCalledWith(saved);
});

it('keeps an empty timeStack enabled on load and fills only its display defaults', () => {
  const saved = { timeStack: {} };
  const change = jest.fn();
  render(<Dynamics params={saved} historyDurationMs={86400000} detectIntervalMs={60000} onParamsChange={change} />);
  expect(screen.getByLabelText('Shift count')).toHaveValue(7);
  expect(screen.getByRole('status')).toHaveTextContent('7 days');
  expect(change).not.toHaveBeenCalled();
});

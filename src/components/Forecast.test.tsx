import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { Forecast } from './Forecast';
import { normalizeQuery } from './queryDefaults';
import { Alert4MLQuery, DEFAULT_FORECAST_PARAMS } from '../types';

jest.mock('@grafana/ui', () => ({
  Combobox: ({
    'aria-label': label,
    options,
    value,
    onChange,
  }: {
    'aria-label'?: string;
    options: Array<{ value: string; label: string }>;
    value: string;
    onChange: (option: { value: string }) => void;
  }) => (
    <select
      aria-label={label}
      value={value}
      onChange={(event) => onChange(options.find((o) => String(o.value) === event.target.value)!)}
    >
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  ),
  Stack: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  InlineField: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  InlineSwitch: ({ value, ...props }: React.InputHTMLAttributes<HTMLInputElement>) => (
    <input type="checkbox" checked={Boolean(value)} {...props} />
  ),
  Input: 'input',
  Collapse: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  TextArea: ({ invalid, ...props }: React.TextareaHTMLAttributes<HTMLTextAreaElement> & { invalid?: boolean }) => (
    <textarea aria-invalid={invalid} {...props} />
  ),
  Button: 'button',
}));

it('keeps calibration opt-in and independent of advanced JSON edits', () => {
  const changed = jest.fn();
  const { rerender } = render(<Forecast params={DEFAULT_FORECAST_PARAMS} onParamsChange={changed} />);
  const mode = screen.getByLabelText('Prediction interval') as HTMLSelectElement;
  expect(mode.value).toBe('standard');
  fireEvent.change(mode, { target: { value: 'calibrated' } });
  expect(changed).toHaveBeenCalledWith({
    ...DEFAULT_FORECAST_PARAMS,
    intervalMode: 'calibrated',
    calibrateIntervals: true,
  });
  rerender(<Forecast params={changed.mock.calls[0][0]} onParamsChange={changed} />);
  fireEvent.change(screen.getByDisplayValue(/numThreads/), {
    target: { value: '{"calibrateIntervals":false,"intervalMode":"dynamic","budget":2}' },
  });
  expect(changed.mock.calls[1][0]).toMatchObject({
    intervalMode: 'calibrated',
    calibrateIntervals: true,
    budget: 2,
    stdDevMultiplier: 2,
  });
});

it('loads saved lowercase lags and gives the canonical spelling precedence', () => {
  const read = (params: object) =>
    normalizeQuery({ detectType: 'forecast', hyperParams: params } as Alert4MLQuery).hyperParams;
  expect(read({ nlags: 12 })).toEqual({ nLags: 12 });
  expect(read({ nlags: 12, nLags: 0 })).toEqual({ nLags: 0 });
});

it('preserves saved calibration and advanced settings when switching intervals', () => {
  const changed = jest.fn();
  const params = {
    ...DEFAULT_FORECAST_PARAMS,
    calibrateIntervals: true,
    stdDevMultiplier: 3,
    allowNegativeBounds: true,
  };
  const { rerender } = render(<Forecast params={params} onParamsChange={changed} />);
  const mode = screen.getByLabelText('Prediction interval') as HTMLSelectElement;
  expect(mode.value).toBe('calibrated');
  fireEvent.change(mode, { target: { value: 'dynamic' } });
  const dynamic = changed.mock.calls[0][0];
  expect(dynamic).toEqual({ ...params, calibrateIntervals: false, intervalMode: 'dynamic' });
  rerender(<Forecast params={dynamic} onParamsChange={changed} />);
  expect(screen.queryByDisplayValue('3')).toBeNull();
  fireEvent.change(mode, { target: { value: 'holdout' } });
  expect(changed.mock.calls[1][0]).toEqual({ ...dynamic, intervalMode: 'holdout' });
});

it('accepts both lag spellings in advanced JSON and rejects invalid lags', () => {
  const changed = jest.fn();
  render(<Forecast params={{ nlags: 12 }} onParamsChange={changed} />);
  const editor = screen.getByDisplayValue(/nLags/);
  fireEvent.change(editor, { target: { value: '{"nlags":7}' } });
  expect(changed).toHaveBeenCalledWith({ nLags: 7 });
  fireEvent.change(editor, { target: { value: '{"nLags":-1}' } });
  expect(changed).toHaveBeenCalledTimes(1);
  expect(screen.getByText(/non-negative integer/)).toBeTruthy();
});

it('enables patterns in adaptive counts and preserves the choice when switching modes', () => {
  const changed = jest.fn();
  const { rerender } = render(<Forecast params={DEFAULT_FORECAST_PARAMS} onParamsChange={changed} />);
  const label = 'Detect sustained shifts';
  expect(screen.queryByLabelText(label)).toBeNull();
  fireEvent.change(screen.getByLabelText('Prediction interval'), { target: { value: 'adaptive' } });
  const adaptive = changed.mock.calls[0][0];
  expect(adaptive.intervalMode).toBe('adaptive');
  rerender(<Forecast params={adaptive} onParamsChange={changed} />);
  const toggle = screen.getByLabelText(label) as HTMLInputElement;
  expect(toggle.checked).toBe(true);
  fireEvent.click(toggle);
  const off = changed.mock.calls[1][0];
  expect(off.detectShifts).toBe(false);
  rerender(<Forecast params={off} onParamsChange={changed} />);
  expect((screen.getByLabelText('Detect freezes') as HTMLInputElement).checked).toBe(true);
  fireEvent.change(screen.getByLabelText('Prediction interval'), { target: { value: 'standard' } });
  expect(changed.mock.calls[2][0]).toMatchObject({ detectShifts: false, intervalMode: 'standard' });
});

it('preserves a legacy opt-out until each new control is explicitly enabled', () => {
  const changed = jest.fn();
  const { rerender } = render(
    <Forecast params={{ intervalMode: 'adaptive', detectPatterns: false }} onParamsChange={changed} />
  );
  const shifts = screen.getByLabelText('Detect sustained shifts') as HTMLInputElement;
  const freezes = screen.getByLabelText('Detect freezes') as HTMLInputElement;
  expect(shifts.checked || freezes.checked).toBe(false);
  fireEvent.click(freezes);
  rerender(<Forecast params={changed.mock.calls[0][0]} onParamsChange={changed} />);
  expect(freezes.checked).toBe(true);
  expect(shifts.checked).toBe(false);
});

it('enables automatic selection for new queries and preserves saved manual lag settings', () => {
  const changed = jest.fn();
  const { rerender } = render(<Forecast params={DEFAULT_FORECAST_PARAMS} onParamsChange={changed} />);
  const selection = screen.getByLabelText('Automatic lag selection') as HTMLInputElement;
  expect(selection.checked).toBe(true);
  rerender(<Forecast params={{ nlags: 7 }} onParamsChange={changed} />);
  expect(selection.checked).toBe(false);
  fireEvent.click(selection);
  expect(changed).toHaveBeenCalledWith({ nLags: 7, autoLags: true });
  rerender(<Forecast params={changed.mock.calls[0][0]} onParamsChange={changed} />);
  fireEvent.change(screen.getByDisplayValue(/nLags/), {
    target: { value: '{"autoLags":false,"nLags":4}' },
  });
  expect(changed.mock.calls[1][0]).toEqual({ nLags: 4, autoLags: true });
});

it('keeps nominal coverage separate from alert controls and advanced JSON', () => {
  const changed = jest.fn();
  render(<Forecast params={{ intervalMode: 'conformal', nLags: 5, stdDevMultiplier: 3 }} onParamsChange={changed} />);
  const coverage = screen.getByLabelText('Target coverage') as HTMLSelectElement;
  expect(coverage.value).toBe('0.95');
  expect(screen.queryByDisplayValue('3')).toBeNull();
  fireEvent.change(coverage, { target: { value: '0.99' } });
  expect(changed.mock.calls[0][0]).toMatchObject({ intervalMode: 'conformal', coverage: 0.99 });
  fireEvent.change(screen.getByDisplayValue(/nLags/), { target: { value: '{"nLags":7,"coverage":1}' } });
  expect(changed.mock.calls[1][0].coverage).toBeUndefined();
  fireEvent.click(screen.getByLabelText('Detect sustained shifts'));
  expect(changed.mock.calls[2][0].detectShifts).toBe(false);
});

it('keeps adaptive limits independent from confirmation and legacy JSON', () => {
  const changed = jest.fn();
  const params = { intervalMode: 'adaptive' as const, nLags: 5, confirmPoints: 2, gapWarmupPoints: 5 };
  render(<Forecast params={params} onParamsChange={changed} />);
  expect(screen.getByText(/Isolated spikes/)).toBeTruthy();
  fireEvent.change(screen.getByLabelText('Boundary tolerance'), { target: { value: '1' } });
  expect(changed).toHaveBeenLastCalledWith({ ...params, tolerancePct: 1 });
  fireEvent.click(screen.getByLabelText('Adapt to volatility'));
  expect(changed).toHaveBeenLastCalledWith({ ...params, volatilityScaling: true });
  fireEvent.change(screen.getByLabelText('Consecutive anomalies'), { target: { value: '1' } });
  expect(changed).toHaveBeenLastCalledWith({ ...params, confirmPoints: 1 });
  fireEvent.change(screen.getByLabelText('Warmup after gaps'), { target: { value: '0' } });
  expect(changed).toHaveBeenLastCalledWith({ ...params, gapWarmupPoints: 0 });
  fireEvent.change(screen.getByDisplayValue(/nLags/), { target: { value: '{"nLags":6,"confirmPoints":1}' } });
  expect(changed).toHaveBeenLastCalledWith({ ...params, nLags: 6 });
});

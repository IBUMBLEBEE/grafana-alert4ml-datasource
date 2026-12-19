import React from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { Kmeans } from './Kmeans';

jest.mock('@grafana/ui', () => ({
  Stack: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  InlineField: ({ children }: React.PropsWithChildren) => <div>{children}</div>,
  InlineSwitch: ({ value, ...props }: React.InputHTMLAttributes<HTMLInputElement>) => (
    <input type="checkbox" checked={Boolean(value)} {...props} />
  ),
  Input: 'input',
  Button: 'button',
  Combobox: ({
    options,
    onChange,
    value,
  }: {
    options: Array<{ value: string; label: string }>;
    onChange: (option: { value: string }) => void;
    value: string;
  }) => (
    <select value={value} onChange={(event) => onChange({ value: event.target.value })}>
      {options.map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  ),
}));

it('keeps sparse counts off on saved queries and offers them only for Balanced', () => {
  const changed = jest.fn();
  const { rerender } = render(
    <Kmeans params={{ v2: { confirmPoints: 2, windowPoints: 3 } }} onParamsChange={changed} />
  );
  const control = screen.getByLabelText('Sparse request counts') as HTMLInputElement;
  expect(control.checked).toBe(false);
  fireEvent.click(control);
  expect(changed).toHaveBeenCalledWith({
    v2: expect.objectContaining({ confirmPoints: 2, windowPoints: 3, sparseCounts: true, noiseFilter: false }),
  });
  rerender(<Kmeans params={{ v2: { profile: 'seasonal' } }} onParamsChange={changed} />);
  expect(screen.queryByLabelText('Sparse request counts')).toBeNull();
});

it('requires an explicit action for the short-history preset and can restore legacy defaults', () => {
  const changed = jest.fn();
  render(<Kmeans params={{ maxModels: 18 }} onParamsChange={changed} />);
  expect(changed).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText('Apply 24h Balanced'));
  expect(changed.mock.calls[0][0]).toMatchObject({
    trainWindowSecs: 86400,
    retrainEverySecs: 3600,
    maxModels: 1,
    minModelsForAlert: 1,
    minTrainVectors: 20,
    seed: 42,
    persistModel: false,
    anomalyThreshold: 99,
    v2: { profile: 'balanced', noiseFilter: false, partialReady: false },
  });
  fireEvent.click(screen.getByText('Reset K-means defaults'));
  expect(changed.mock.calls[1][0].maxModels).toBe(18);
  expect(changed.mock.calls[1][0].v2).toBeUndefined();
});

it('selects per-metric features without changing votes, readiness or the training schedule', () => {
  const changed = jest.fn();
  const params = { maxModels: 6, v2: { quorumPercent: 80, confirmPoints: 2, windowPoints: 3 } };
  const { rerender } = render(<Kmeans params={params} onParamsChange={changed} />);
  expect(changed).not.toHaveBeenCalled();
  fireEvent.change(screen.getByText('Per metric (auto)').closest('select')!, { target: { value: 'metric' } });
  const selected = changed.mock.calls[0][0];
  expect(selected).toMatchObject({
    maxModels: 6,
    v2: { ...params.v2, profile: 'metric', partialReady: false, noiseFilter: false },
  });
  rerender(<Kmeans params={selected} onParamsChange={changed} />);
  expect(screen.queryByLabelText('Sparse request counts')).toBeNull();
  expect(screen.getByText(/Avoid cumulative counters/)).toBeTruthy();
});

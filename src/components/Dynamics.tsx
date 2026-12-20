import React, { ChangeEvent, useState, useEffect, useCallback } from 'react';
import { Stack, InlineField, Input, Combobox, TextArea, Button, Collapse } from '@grafana/ui';
import { DEFAULT_TIME_STACK, LEGACY_DYNAMICS_PARAMS, DynamicsParams, TimeStackParams } from '../types';

interface DynamicsProps {
  params: DynamicsParams;
  historyDurationMs: number;
  detectIntervalMs: number;
  onParamsChange: (params: DynamicsParams) => void;
}

const TREND_OPTIONS = [
  { label: 'Daily', value: 'daily' },
  { label: 'Weekly', value: 'weekly' },
  { label: 'Monthly', value: 'monthly' },
  { label: 'None', value: 'none' },
];

// Keys managed by dedicated UI controls
const DEDICATED_KEYS: Array<keyof DynamicsParams> = ['timeStack', 'trend', 'stdDevMultiplier', 'transitionMinutes'];

function getAdvancedParams(params: DynamicsParams): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(params)) {
    if (!DEDICATED_KEYS.includes(key as keyof DynamicsParams)) {
      result[key] = value;
    }
  }
  return result;
}

const SHIFT_HOURS = new Map([
  ['1h', 1],
  ['6h', 6],
  ['12h', 12],
  ['1d', 24],
  ['24h', 24],
  ['7d', 168],
  ['1w', 168],
  ['30d', 720],
]);

function StackControls({ params, onParamsChange, historyDurationMs, detectIntervalMs }: DynamicsProps) {
  const stack = { ...DEFAULT_TIME_STACK, ...params.timeStack };
  const { timeShiftUnit, timeShiftStart, timeShiftEnd, aggregate, xFilesFactor } = stack;
  const count = timeShiftEnd - timeShiftStart;
  const { alignToInterval, ...exact } = stack;
  const { limitRepeatedSpikes, ...unlimited } = stack;
  const { protectLevelShift, ...rolling } = stack;
  const { adaptHighLevel, earlyBreakout, reduceOnly, confirmBias, ...pointwise } = stack;
  const { residualCoverage, ...symmetric } = pointwise;
  const adaptive = { ...pointwise, adaptHighLevel: true };
  const modes: Record<string, TimeStackParams> = {
    point: pointwise,
    reduce: { ...adaptive, reduceOnly: true },
    confirm: { ...adaptive, reduceOnly: true, confirmBias: true },
    adaptive,
    breakout: { ...adaptive, earlyBreakout: true },
  };
  const { historyGuard: guard, ...unrestricted } = stack;
  const reserve = guard?.reserveShifts ?? 0;
  const setLimit = (side: 'min' | 'max', value: number) => {
    const next = { ...guard };
    if (Number.isFinite(value)) {
      next[side] = value;
    } else {
      delete next[side];
    }
    onParamsChange({
      ...params,
      timeStack: next.min == null && next.max == null ? unrestricted : { ...stack, historyGuard: next },
    });
  };
  const coverages = [0.9, 0.95, 0.98, 0.99];
  if (residualCoverage != null && !coverages.includes(residualCoverage)) {
    coverages.push(residualCoverage);
  }
  const update = (patch: TimeStackParams) => onParamsChange({ ...params, timeStack: { ...stack, ...patch } });
  const units = ['1h', '6h', '12h', '1d', '7d', '30d'];
  if (!units.includes(timeShiftUnit)) {
    units.push(timeShiftUnit);
  }
  const unitHours = SHIFT_HOURS.get(timeShiftUnit);
  const levelEnabled =
    protectLevelShift && unitHours === 24 && aggregate === 'median' && timeShiftStart === 1 && count === 7 && !guard;
  const historyHours = levelEnabled ? 49 * 24 : unitHours && unitHours * (timeShiftEnd - 1 + reserve);
  return (
    <Stack direction="column" gap={1}>
      <Stack gap={1} wrap="wrap">
        <InlineField
          label="Time shift"
          tooltip="Fixed UTC duration between historical samples, independent of panel zoom."
        >
          <Combobox
            options={units.map((value) => ({ label: value, value }))}
            value={timeShiftUnit}
            onChange={({ value }) => update({ timeShiftUnit: value })}
            width={14}
          />
        </InlineField>
        <InlineField label="Aggregation">
          <Combobox<string>
            options={[
              { label: 'Median', value: 'median' },
              { label: 'Average', value: 'average' },
            ]}
            value={aggregate === 'avg' ? 'average' : aggregate}
            onChange={({ value }) => update({ aggregate: value === 'median' ? 'median' : 'average' })}
            width={18}
          />
        </InlineField>
        <InlineField
          label="Timestamp matching"
          tooltip="For irregular samples, group by UTC Detect Interval. Only the last row in each interval trains the model. All observations are scored separately."
        >
          <Combobox
            options={[
              { label: 'Exact timestamp', value: 'exact' },
              { label: 'UTC interval', value: 'interval' },
            ]}
            width={24}
            value={alignToInterval ? 'interval' : 'exact'}
            onChange={({ value }) =>
              onParamsChange({
                ...params,
                timeStack: value === 'interval' ? { ...exact, alignToInterval: true } : exact,
              })
            }
          />
        </InlineField>
      </Stack>
      <Stack gap={1} wrap="wrap">
        <InlineField
          label="First shift"
          tooltip="1 starts with the previous period. Larger values skip recent periods."
        >
          <Input
            type="number"
            min={1}
            step={1}
            width={12}
            value={timeShiftStart}
            onChange={(e) => {
              const first = e.currentTarget.valueAsNumber;
              if (Number.isInteger(first) && first >= 1 && first + count <= 0xffffffff) {
                update({ timeShiftStart: first, timeShiftEnd: first + count });
              }
            }}
          />
        </InlineField>
        <InlineField label="Shift count" tooltip="Number of previous periods to include, from 1 to 366.">
          <Input
            type="number"
            min={1}
            max={366}
            step={1}
            width={12}
            value={count}
            onChange={(e) => {
              const n = e.currentTarget.valueAsNumber;
              if (Number.isInteger(n) && n >= 1 && n <= 366) {
                update({ timeShiftEnd: timeShiftStart + n });
              }
            }}
          />
        </InlineField>
        <InlineField
          label="xFilesFactor"
          tooltip="Minimum fraction of historical shifts with finite values. A center always needs at least one match."
        >
          <Input
            type="number"
            min={0}
            max={1}
            step={0.05}
            width={12}
            value={xFilesFactor}
            onChange={(e) => {
              const fraction = e.currentTarget.valueAsNumber;
              if (fraction >= 0 && fraction <= 1) {
                update({ xFilesFactor: fraction });
              }
            }}
          />
        </InlineField>
        <InlineField
          label="Repeated spikes"
          tooltip="Limit one side of the interval after two similar extremes at the same phase. A new recurring workload may also trigger alerts."
        >
          <Combobox
            options={[
              { label: 'Off', value: 'off' },
              { label: 'Limit spread', value: 'limit' },
            ]}
            width={19}
            value={limitRepeatedSpikes ? 'limit' : 'off'}
            onChange={({ value }) =>
              onParamsChange({
                ...params,
                timeStack: value === 'limit' ? { ...stack, limitRepeatedSpikes: true } : unlimited,
              })
            }
          />
        </InlineField>
        <InlineField
          label="Sustained shift"
          tooltip="Choose the direction that represents a fault. A normal capacity change in that direction can cause prolonged alerts."
        >
          <Combobox
            options={[
              { label: 'Off', value: 'off' },
              { label: 'High level', value: 'high' },
              { label: 'Low level', value: 'low' },
            ]}
            width={19}
            value={protectLevelShift ?? 'off'}
            onChange={({ value }) =>
              onParamsChange({
                ...params,
                timeStack: value === 'high' || value === 'low' ? { ...stack, protectLevelShift: value } : rolling,
              })
            }
          />
        </InlineField>
      </Stack>
      {protectLevelShift && (
        <div role="status">
          {levelEnabled && detectIntervalMs <= 3600000
            ? `Protection needs 14 stable days. With 90–95% daily pair coverage, it needs 95% overall history coverage and two days of confirmation. With the requested history, changes up to ${
                Math.max(49, Math.floor(historyDurationMs / 86400000)) - 14
              } days old can be checked. Continued shifts need daily confirmation. On a stable return, only the recovery side can widen. Residual calibration uses 7 days.`
            : 'Sustained shift protection is inactive. Use a daily median, First shift 1, Shift count 7, no operating limits and a Detect Interval of one hour or less.'}
        </div>
      )}
      {limitRepeatedSpikes && (
        <div role="status">
          {aggregate === 'median' && timeShiftStart === 1 && count >= 7 && reserve === 0
            ? 'With complete history, the final interval can narrow on the side of repeated spikes. Verify false alarms before enabling alerts.'
            : 'Repeated spike protection is inactive. Use Median, First shift 1, at least 7 shifts and no reserve.'}
        </div>
      )}
      <Stack gap={1} wrap="wrap">
        {(['min', 'max'] as const).map((side) => (
          <InlineField
            key={side}
            label={side === 'min' ? 'Operating minimum' : 'Operating maximum'}
            tooltip="Optional inclusive limit in metric units. Values outside it trigger alerts on scorable points and cannot train later baselines. Clear both limits to disable."
          >
            <Input
              type="number"
              step="any"
              width={14}
              placeholder="No limit"
              value={guard?.[side] ?? ''}
              onChange={(e) => setLimit(side, e.currentTarget.valueAsNumber)}
            />
          </InlineField>
        ))}
        {guard && (
          <InlineField
            label="Reserve shifts"
            tooltip="Search this many older periods for same-time replacements of excluded values. Ordinary gaps stay missing."
          >
            <Input
              type="number"
              min={0}
              max={366 - count}
              step={1}
              width={12}
              value={reserve}
              onChange={(e) => {
                const n = e.currentTarget.valueAsNumber;
                if (Number.isInteger(n) && n >= 0 && n <= 366 - count) {
                  update({ historyGuard: { ...guard, reserveShifts: n } });
                }
              }}
            />
          </InlineField>
        )}
      </Stack>
      {guard && (
        <div>
          Values outside the operating range trigger alerts when bounds are available and are excluded from training. A
          long incident can exhaust the reserve and leave signals unavailable.
        </div>
      )}
      {guard?.min != null && guard?.max != null && guard.min > guard.max && (
        <div role="alert">Operating minimum must not exceed operating maximum.</div>
      )}
      {reserve + count > 366 && <div role="alert">Shift count and reserve shifts cannot exceed 366 in total.</div>}
      {alignToInterval && 86400000 % detectIntervalMs !== 0 && (
        <div role="alert">UTC interval matching requires Detect Interval to divide one day evenly.</div>
      )}
      {alignToInterval && (
        <div>UTC intervals can make more points eligible for alerts. Empty intervals stay missing.</div>
      )}
      {!guard && !alignToInterval && !levelEnabled && (
        <code>{`aggregate(timeStack(series, "${timeShiftUnit}", ${timeShiftStart}, ${timeShiftEnd}), "${aggregate}", ${xFilesFactor})`}</code>
      )}
      {historyHours != null && historyHours * 3600000 > historyDurationMs && (
        <div role="status">
          History automatically extends to {historyHours % 24 ? historyHours + ' hours' : historyHours / 24 + ' days'}{' '}
          {levelEnabled ? 'to check for sustained shifts.' : 'to include the earliest shift.'}
        </div>
      )}
      {unitHours != null && (unitHours * 3600000) % detectIntervalMs !== 0 && (
        <div role="alert">Time shift must be a multiple of Detect Interval.</div>
      )}
      <Stack gap={1} wrap="wrap">
        <InlineField
          label="Interval method"
          tooltip="Residual quantiles use past prediction errors and update each tail after a valid observation."
        >
          <Combobox
            options={[
              { label: 'Symmetric (V2)', value: 'symmetric' },
              { label: 'Residual quantiles (experimental)', value: 'residual' },
            ]}
            width={36}
            value={residualCoverage == null ? 'symmetric' : 'residual'}
            onChange={({ value }) =>
              onParamsChange({
                ...params,
                timeStack: value === 'residual' ? { ...stack, residualCoverage: residualCoverage ?? 0.98 } : symmetric,
              })
            }
          />
        </InlineField>
        {residualCoverage != null && (
          <InlineField
            label="Target coverage"
            tooltip="Target coverage of the reference interval before any event adjustments. Actual coverage depends on the series."
          >
            <Combobox<number>
              width={14}
              options={coverages.map((value) => ({ label: Number((100 * value).toFixed(3)) + '%', value }))}
              value={residualCoverage}
              onChange={({ value }) => update({ residualCoverage: value })}
            />
          </InlineField>
        )}
        {residualCoverage != null && (
          <InlineField
            label="Event handling"
            tooltip="Use recent deviations to adjust the alert bounds while keeping the same baseline."
          >
            <Combobox
              width={42}
              options={[
                { label: 'Pointwise (default)', value: 'point' },
                { label: 'Reduce alerts only (experimental)', value: 'reduce' },
                { label: 'Reduce + confirm deviations (experimental)', value: 'confirm' },
                { label: 'Adapt to stable increases (experimental)', value: 'adaptive' },
                { label: 'Adaptive + early breakout (experimental)', value: 'breakout' },
              ]}
              value={
                confirmBias
                  ? 'confirm'
                  : reduceOnly
                  ? 'reduce'
                  : earlyBreakout
                  ? 'breakout'
                  : adaptHighLevel
                  ? 'adaptive'
                  : 'point'
              }
              onChange={({ value }) => onParamsChange({ ...params, timeStack: modes[value] })}
            />
          </InlineField>
        )}
      </Stack>
      {residualCoverage != null && adaptHighLevel && (
        <div role="alert">
          Use only when a stable load increase is acceptable. A persistent high incident can stop alerting after six
          hours.{' '}
          {reduceOnly
            ? 'Only existing pointwise alerts can remain. Some incidents may be missed or reported later.'
            : 'Isolated spikes may be missed and repeated deviations can trigger additional alerts.'}
        </div>
      )}
      {residualCoverage != null && confirmBias && (
        <div role="status">
          Ten consecutive deviations on the same side can restore the pointwise threshold. This can trigger earlier
          alerts and more false positives than Reduce alerts only.
        </div>
      )}
      {residualCoverage != null && earlyBreakout && (
        <div role="status">
          Early breakout checks sustained reversals when the historical cycle is predictive. It requires a change of
          more than 20% from a positive baseline and at least six matching shifts per point.{' '}
          {count < 6 && 'Increase Shift count to at least 6 to enable this check.'}
        </div>
      )}
      {residualCoverage != null && !adaptHighLevel && (
        <div>
          Each side can widen by up to 25%. This can reduce false alarms and delay detection. Fewer than{' '}
          {Math.ceil(2 / (1 - residualCoverage) - 1e-9)} valid historical errors keeps the symmetric interval.
        </div>
      )}
      <div>
        A single matching shift supplies only the baseline. Bounds and alert signals require at least two matches.
      </div>
    </Stack>
  );
}

export const Dynamics: React.FC<DynamicsProps> = (props) => {
  const { params, onParamsChange } = props;
  const { timeStack, ...legacy } = params;
  return (
    <Stack direction="column" gap={1}>
      <InlineField label="Baseline method">
        <Combobox
          options={[
            { label: 'Graphite timeStack (Alpha)', value: 'timeStack' },
            { label: 'Hourly buckets (legacy)', value: 'legacy' },
          ]}
          value={timeStack ? 'timeStack' : 'legacy'}
          onChange={({ value }) =>
            onParamsChange(value === 'legacy' ? legacy : { ...legacy, timeStack: { ...DEFAULT_TIME_STACK } })
          }
          width={28}
        />
      </InlineField>
      {timeStack ? <StackControls {...props} /> : <HourlyControls {...props} />}
      <InlineField
        label={timeStack ? 'Interval multiplier' : 'Std Dev Multiplier'}
        tooltip={
          timeStack
            ? 'Scales the larger of the sample-adjusted spread and historical seasonal error. The baseline is unchanged.'
            : 'Standard deviation multiplier for upper and lower bounds.'
        }
      >
        <Input
          value={params.stdDevMultiplier ?? LEGACY_DYNAMICS_PARAMS.stdDevMultiplier}
          onChange={(e) => {
            const value = e.currentTarget.valueAsNumber;
            if (value > 0) {
              onParamsChange({ ...params, stdDevMultiplier: value });
            }
          }}
          type="number"
          step="0.1"
          min="0.1"
        />
      </InlineField>
    </Stack>
  );
};

function HourlyControls({ params, onParamsChange }: DynamicsProps) {
  const [jsonText, setJsonText] = useState(() => JSON.stringify(getAdvancedParams(params), null, 2));
  const [jsonError, setJsonError] = useState<string | null>(null);
  const [isAdvancedOpen, setIsAdvancedOpen] = useState(false);

  useEffect(() => {
    setJsonText(JSON.stringify(getAdvancedParams(params), null, 2));
    setJsonError(null);
  }, [params.trend]); // eslint-disable-line react-hooks/exhaustive-deps -- preserve in-progress JSON edits

  const onJsonChange = useCallback(
    (e: ChangeEvent<HTMLTextAreaElement>) => {
      const text = e.target.value;
      setJsonText(text);
      try {
        const parsed = JSON.parse(text);
        setJsonError(null);
        const merged: DynamicsParams = { ...params };
        for (const [key, value] of Object.entries(parsed)) {
          if (!DEDICATED_KEYS.includes(key as keyof DynamicsParams)) {
            (merged as any)[key] = value;
          }
        }
        onParamsChange(merged);
      } catch {
        setJsonError('Invalid JSON');
      }
    },
    [params, onParamsChange]
  );

  const onResetDefaults = useCallback(() => {
    const defaults = getAdvancedParams(LEGACY_DYNAMICS_PARAMS);
    setJsonText(JSON.stringify(defaults, null, 2));
    setJsonError(null);
    const merged: DynamicsParams = { ...params };
    for (const [key, value] of Object.entries(defaults)) {
      (merged as any)[key] = value;
    }
    onParamsChange(merged);
  }, [params, onParamsChange]);

  return (
    <Stack direction="column" gap={1}>
      <InlineField
        label="Trend"
        tooltip="Seasonal grouping strategy: Daily (hourly buckets), Weekly (weekday×hour), Monthly (day×hour), None (single bucket)"
      >
        <Combobox
          options={TREND_OPTIONS}
          value={params.trend || LEGACY_DYNAMICS_PARAMS.trend}
          onChange={({ value }) => onParamsChange({ ...params, trend: value })}
        />
      </InlineField>
      <InlineField
        label="Transition Minutes"
        tooltip="Soft-blend window across hour buckets (default 15). Reduces false anomalies at hour boundaries. Set 0 for stair-step buckets."
      >
        <Input
          value={params.transitionMinutes ?? LEGACY_DYNAMICS_PARAMS.transitionMinutes}
          onChange={(event: ChangeEvent<HTMLInputElement>) => {
            const val = parseInt(event.target.value, 10);
            if (!isNaN(val) && val >= 0) {
              onParamsChange({ ...params, transitionMinutes: val });
            }
          }}
          type="number"
          step="1"
          min="0"
          max="30"
        />
      </InlineField>
      <Collapse
        label="Advanced Parameters (JSON)"
        isOpen={isAdvancedOpen}
        onToggle={() => setIsAdvancedOpen(!isAdvancedOpen)}
        collapsible
      >
        <div style={{ padding: '8px 0' }}>
          <TextArea
            value={jsonText}
            onChange={onJsonChange}
            rows={4}
            invalid={!!jsonError}
            style={{ fontFamily: 'monospace', fontSize: 12 }}
          />
          {jsonError && <div style={{ color: '#ff4d4f', fontSize: 12, marginTop: 2 }}>{jsonError}</div>}
          <Button size="sm" variant="secondary" onClick={onResetDefaults} style={{ marginTop: 4 }}>
            Reset to Defaults
          </Button>
        </div>
      </Collapse>
    </Stack>
  );
}

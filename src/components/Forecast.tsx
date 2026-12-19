import React, { ChangeEvent, useState, useEffect, useCallback } from 'react';
import { normalizeForecastParams } from './queryDefaults';
import { ForecastIntervalMode, ForecastParams, DEFAULT_FORECAST_PARAMS } from '../types';
import { Combobox, Stack, InlineField, Input, InlineSwitch, TextArea, Button, Collapse } from '@grafana/ui';

// Keys managed by dedicated UI controls (not in the JSON editor)
const DEDICATED_KEYS: Array<keyof ForecastParams> = [
  'periods',
  'autoLags',
  'stdDevMultiplier',
  'allowNegativeBounds',
  'calibrateIntervals',
  'intervalMode',
  'coverage',
  'detectPatterns',
  'detectShifts',
  'detectFreezes',
  'tolerancePct',
  'volatilityScaling',
  'confirmPoints',
  'gapWarmupPoints',
  'uuid',
  'modelName',
];

/** Extract only the advanced (JSON-editable) parameters from ForecastParams */
function getAdvancedParams(params: ForecastParams): Record<string, unknown> {
  const result: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(params)) {
    if (!DEDICATED_KEYS.includes(key as keyof ForecastParams)) {
      result[key] = value;
    }
  }
  return result;
}

const INTERVAL_MODES: Array<{ value: ForecastIntervalMode; label: string }> = [
  { value: 'standard', label: 'Standard deviation' },
  { value: 'calibrated', label: 'Calibrate intervals' },
  { value: 'dynamic', label: 'Dynamic 2–3σ (experimental)' },
  { value: 'adaptive', label: 'Adaptive counts (experimental)' },
  { value: 'conformal', label: 'Conformal (experimental)' },
  { value: 'holdout', label: 'Holdout σ (experimental)' },
];

interface ForecastProps {
  params: ForecastParams;
  onParamsChange: (params: ForecastParams) => void;
}

export const Forecast: React.FC<ForecastProps> = ({ params: saved, onParamsChange }) => {
  const params = normalizeForecastParams(saved);
  const mode = params.intervalMode ?? (params.calibrateIntervals ? 'calibrated' : 'standard');
  const [jsonText, setJsonText] = useState(() => JSON.stringify(getAdvancedParams(params), null, 2));
  const [jsonError, setJsonError] = useState<string | null>(null);
  const [isAdvancedOpen, setIsAdvancedOpen] = useState(false);

  // Sync jsonText when params change from outside (e.g. detect type switch)
  useEffect(() => {
    setJsonText(JSON.stringify(getAdvancedParams(params), null, 2));
    setJsonError(null);
  }, [params.modelName]); // eslint-disable-line react-hooks/exhaustive-deps -- preserve in-progress JSON edits

  const onJsonChange = useCallback(
    (e: ChangeEvent<HTMLTextAreaElement>) => {
      const text = e.target.value;
      setJsonText(text);
      try {
        const parsed = JSON.parse(text);
        if (!parsed || Array.isArray(parsed) || typeof parsed !== 'object') {
          setJsonError('Expected a JSON object');
          return;
        }
        const advanced = normalizeForecastParams(parsed);
        if (advanced.nLags !== undefined && (!Number.isSafeInteger(advanced.nLags) || advanced.nLags < 0)) {
          setJsonError('nLags must be a non-negative integer');
          return;
        }
        setJsonError(null);
        onParamsChange({ ...params, ...getAdvancedParams(advanced) });
      } catch {
        setJsonError('Invalid JSON');
      }
    },
    [params, onParamsChange]
  );

  const onResetDefaults = useCallback(() => {
    const defaults = getAdvancedParams(DEFAULT_FORECAST_PARAMS);
    setJsonText(JSON.stringify(defaults, null, 2));
    setJsonError(null);
    onParamsChange({ ...params, ...defaults });
  }, [params, onParamsChange]);

  return (
    <Stack direction="column" gap={1}>
      <InlineField label="Periods">
        <Input
          value={params.periods ?? DEFAULT_FORECAST_PARAMS.periods}
          onChange={(event: ChangeEvent<HTMLInputElement>) =>
            onParamsChange({ ...params, periods: event.target.value })
          }
        />
      </InlineField>
      <InlineField
        label="Automatic lag selection"
        tooltip="Keep the configured lag features. Use timestamps to handle gaps and learn a recent level or repeating cycle from history when it improves on the previous value."
      >
        <InlineSwitch
          aria-label="Automatic lag selection"
          value={params.autoLags ?? false}
          onChange={(e) => onParamsChange({ ...params, autoLags: e.currentTarget.checked })}
        />
      </InlineField>
      <InlineField
        label="Prediction interval"
        tooltip="Adaptive counts can use the previous observation during short histories. Conformal tunes the model on historical data and learns from each completed sample."
      >
        <Combobox<ForecastIntervalMode>
          aria-label="Prediction interval"
          options={INTERVAL_MODES}
          value={mode}
          width={36}
          onChange={({ value }) =>
            onParamsChange({ ...params, intervalMode: value, calibrateIntervals: value === 'calibrated' })
          }
        />
      </InlineField>
      <InlineField
        label="Consecutive anomalies"
        tooltip="Require this many adjacent anomalous samples before marking the chart or returning 1. Missing data and a new UTC model day restart the count."
      >
        <Combobox<number>
          aria-label="Consecutive anomalies"
          width={14}
          options={Array.from({ length: 10 }, (_, i) => ({ value: i + 1, label: String(i + 1) }))}
          value={params.confirmPoints ?? 1}
          onChange={({ value }) => onParamsChange({ ...params, confirmPoints: value })}
        />
      </InlineField>
      {(params.confirmPoints ?? 1) > 1 && (
        <div>Isolated spikes will be suppressed. Pending points return 0. Earlier markers are never backfilled.</div>
      )}
      <InlineField
        label="Warmup after gaps"
        tooltip="Number of uninterrupted samples needed before resuming decisions after missing data. During warmup the result is null."
      >
        <Combobox<number>
          aria-label="Warmup after gaps"
          width={18}
          options={Array.from({ length: 65 }, (_, value) => ({ value, label: value ? String(value) : 'Off' }))}
          value={params.gapWarmupPoints ?? 0}
          onChange={({ value }) => onParamsChange({ ...params, gapWarmupPoints: value })}
        />
      </InlineField>
      {mode === 'adaptive' && (
        <>
          <InlineField
            label="Boundary tolerance"
            tooltip="For trained dense counts with a forecast of at least 20, widen each side by this percentage of the forecast. Pattern detection stays active."
          >
            <Combobox<number>
              aria-label="Boundary tolerance"
              width={16}
              options={[0, 0.25, 0.5, 1, 2, 3, 4, 5].map((value) => ({ value, label: value + '%' }))}
              value={params.tolerancePct ?? 0}
              onChange={({ value }) => onParamsChange({ ...params, tolerancePct: value })}
            />
          </InlineField>
          <InlineField
            label="Adapt to volatility"
            tooltip="For trained dense counts, widen each half-width by up to 20% based on the previous 16 prediction errors."
          >
            <InlineSwitch
              aria-label="Adapt to volatility"
              value={params.volatilityScaling ?? false}
              onChange={(event) => onParamsChange({ ...params, volatilityScaling: event.currentTarget.checked })}
            />
          </InlineField>
        </>
      )}
      {mode === 'conformal' && (
        <>
          <InlineField
            label="Target coverage"
            tooltip="Nominal coverage of the one-step prediction interval. Drift and correlated samples can change observed coverage."
          >
            <Combobox<number>
              aria-label="Target coverage"
              options={[0.8, 0.9, 0.95, 0.98, 0.99].map((value) => ({ value, label: Math.round(100 * value) + '%' }))}
              width={14}
              value={params.coverage ?? 0.95}
              onChange={({ value }) => onParamsChange({ ...params, coverage: value })}
            />
          </InlineField>
          <div>
            Forecast learns from past errors and checks 4- and 16-bucket averages. Displayed bounds include noise
            filters. Sustained shifts and freezes can trigger inside the band. Short histories and sparse counts use
            Adaptive counts. With negative bounds enabled, short histories use a signed 2σ interval.
          </div>
        </>
      )}
      {(mode === 'adaptive' || mode === 'conformal') && (
        <>
          {mode === 'adaptive' && (
            <div>
              For non-negative values. Dense counts use separate limits and may use the previous value or return null
              during warmup. Small positive fractional values use robust bounds. Sparse counts use dynamic bounds. Match
              Detect Interval to the upstream samples.
            </div>
          )}
          <InlineField
            label="Detect sustained shifts"
            tooltip="Check repeated prediction errors and sustained changes from a stable historical level. In Conformal this also controls alarms from 4- and 16-bucket averages."
          >
            <InlineSwitch
              aria-label="Detect sustained shifts"
              value={params.detectShifts ?? params.detectPatterns ?? true}
              onChange={(e) => onParamsChange({ ...params, detectShifts: e.currentTarget.checked })}
            />
          </InlineField>
          <InlineField
            label="Detect freezes"
            tooltip="Dense counts only. Four identical counts after a variable period can trigger inside the interval."
          >
            <InlineSwitch
              aria-label="Detect freezes"
              value={params.detectFreezes ?? params.detectPatterns ?? true}
              onChange={(e) => onParamsChange({ ...params, detectFreezes: e.currentTarget.checked })}
            />
          </InlineField>
        </>
      )}
      {mode === 'dynamic' && (
        <div>
          For non-negative counts. Half-width is 30% of the forecast, bounded by 2σ and 3σ. The lower bound is at least
          zero.
        </div>
      )}
      {(mode === 'holdout' || mode === 'calibrated') && (
        <div>
          {mode === 'holdout'
            ? 'Use the standard deviation of historical holdout errors.'
            : 'Widen the training interval with historical error percentiles.'}{' '}
          A second fit needs at least 100 training points and 100 holdout errors. Signals are null during warm-up.
        </div>
      )}
      {mode !== 'dynamic' && mode !== 'adaptive' && (
        <>
          {mode !== 'conformal' && (
            <InlineField label="Std Dev Multiplier">
              <Input
                value={params.stdDevMultiplier ?? DEFAULT_FORECAST_PARAMS.stdDevMultiplier}
                onChange={(event: ChangeEvent<HTMLInputElement>) =>
                  onParamsChange({ ...params, stdDevMultiplier: parseFloat(event.target.value) })
                }
              />
            </InlineField>
          )}
          <InlineField label="Allow Negative Bounds">
            <InlineSwitch
              value={params.allowNegativeBounds}
              onChange={(e) => e && onParamsChange({ ...params, allowNegativeBounds: e.currentTarget.checked })}
            />
          </InlineField>
        </>
      )}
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
            rows={10}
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
};

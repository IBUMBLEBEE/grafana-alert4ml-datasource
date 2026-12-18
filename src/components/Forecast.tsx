import React, { ChangeEvent, useState, useEffect, useCallback } from 'react';
import { normalizeForecastParams } from './queryDefaults';
import { ForecastIntervalMode, ForecastParams, DEFAULT_FORECAST_PARAMS } from '../types';
import { Combobox, Stack, InlineField, Input, InlineSwitch, TextArea, Button, Collapse } from '@grafana/ui';

// Keys managed by dedicated UI controls (not in the JSON editor)
const DEDICATED_KEYS: Array<keyof ForecastParams> = [
  'periods',
  'stdDevMultiplier',
  'allowNegativeBounds',
  'calibrateIntervals',
  'intervalMode',
  'detectPatterns',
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
          value={params.periods}
          onChange={(event: ChangeEvent<HTMLInputElement>) =>
            onParamsChange({ ...params, periods: event.target.value })
          }
        />
      </InlineField>
      <InlineField
        label="Prediction interval"
        tooltip="Adaptive counts can use the previous observation during short histories. Other modes keep the point forecast."
      >
        <Combobox<ForecastIntervalMode>
          options={INTERVAL_MODES}
          value={mode}
          width={36}
          onChange={({ value }) =>
            onParamsChange({ ...params, intervalMode: value, calibrateIntervals: value === 'calibrated' })
          }
        />
      </InlineField>
      {mode === 'adaptive' && (
        <>
          <div>
            For non-negative counts. Fits separate lower and upper limits. Short histories may use the previous value or
            return null. Sparse counts use dynamic bounds.
          </div>
          <InlineField
            label="Detect shifts and freezes"
            tooltip="Dense traffic only. Sustained changes and repeated counts can trigger inside the interval. Set Detect Interval to match the upstream samples."
          >
            <InlineSwitch
              aria-label="Detect shifts and freezes"
              value={params.detectPatterns ?? true}
              onChange={(e) => onParamsChange({ ...params, detectPatterns: e.currentTarget.checked })}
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
          <InlineField label="Std Dev Multiplier">
            <Input
              value={params.stdDevMultiplier}
              onChange={(event: ChangeEvent<HTMLInputElement>) =>
                onParamsChange({ ...params, stdDevMultiplier: parseFloat(event.target.value) })
              }
            />
          </InlineField>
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

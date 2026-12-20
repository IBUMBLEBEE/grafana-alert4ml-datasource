import React, { useState, useCallback, useRef, useMemo } from 'react';
import { Button, InlineField, Stack, Combobox, Collapse, type ComboboxOption } from '@grafana/ui';
import { QueryNotice } from './QueryNotice';
import {
  Alert4MLQuery,
  SUPPORT_DETECT_OPTIONS,
  Alert4MLDetectType,
  DEFAULT_TIME_RANGE,
  Alert4MLBaselineDetectType,
  ForecastParams,
  DEFAULT_FORECAST_PARAMS,
  KmeansParams,
  DEFAULT_KMEANS_PARAMS,
  DynamicsParams,
  LEGACY_DYNAMICS_PARAMS,
  HistoryDuration,
  DETECT_INTERVAL_OPTIONS,
  HISTORY_TIME_RANGE_OPTIONS,
  LEGACY_FUNNEL_DETECT_TYPE,
} from '../types';
import { Dynamics } from './Dynamics';
import { Forecast } from './Forecast';
import { Kmeans } from './Kmeans';

import type { UpdateQuery } from './QueryEditorv2';
import { modelDefaults } from './queryDefaults';
export function DetectionSettings({ query, update }: { query: Alert4MLQuery; update: UpdateQuery }) {
  const [isHyperParamsOpen, setIsHyperParamsOpen] = useState<boolean>(false);
  // Cache hyperParams (+ history) per detectType so switching models restores
  // the user's last edits instead of resetting to defaults.
  type CachedModelState = {
    hyperParams: Alert4MLQuery['hyperParams'];
    historyTimeRange: HistoryDuration;
    detectIntervalMs?: number;
  };
  const modelParamsCacheRef = useRef<Record<string, CachedModelState>>({});
  const lastDetectTypeBySupportRef = useRef<Record<string, string>>({});

  const { supportDetect, detectType, hyperParams, historyTimeRange } = query;
  const supportDetectComboboxOptions: Array<ComboboxOption<string>> = useMemo(() => {
    return SUPPORT_DETECT_OPTIONS.map((opt) => ({
      label: opt.label ?? (opt.value as string),
      value: opt.value as string,
      description: opt.description,
    }));
  }, []);

  const rememberCurrentModelState = useCallback(() => {
    if (!detectType) {
      return;
    }
    modelParamsCacheRef.current[detectType] = {
      hyperParams,
      historyTimeRange,
      detectIntervalMs: query.detectIntervalMs,
    };
    if (supportDetect) {
      lastDetectTypeBySupportRef.current[supportDetect] = detectType;
    }
  }, [detectType, hyperParams, historyTimeRange, supportDetect, query.detectIntervalMs]);

  const resolveModelState = (type: string) => modelParamsCacheRef.current[type] ?? modelDefaults(type);

  const onSupportDetectChange = (opt: ComboboxOption<string>) => {
    if (opt.value === supportDetect) {
      return;
    }
    rememberCurrentModelState();

    const types = SUPPORT_DETECT_OPTIONS.find((option) => option.value === opt.value)?.detectTypes || [];
    const preferred = lastDetectTypeBySupportRef.current[opt.value];
    const newDetectType =
      (preferred && types.some((t) => t.value === preferred) ? preferred : undefined) ||
      (types[0]?.value as string | undefined) ||
      Alert4MLDetectType.Kmeans;
    const restored = resolveModelState(newDetectType);

    lastDetectTypeBySupportRef.current[opt.value] = newDetectType;
    update({
      supportDetect: opt.value,
      detectType: newDetectType,
      ...restored,
    });
  };

  const detectTypeComboboxOptions: Array<ComboboxOption<string>> = useMemo(() => {
    const types = SUPPORT_DETECT_OPTIONS.find((opt) => opt.value === supportDetect)?.detectTypes || [];
    return types.map((t) => ({
      label: t.label ?? (t.value as string),
      value: t.value as string,
      description: t.description,
    }));
  }, [supportDetect]);

  const onDetectTypeChange = (opt: ComboboxOption<string>) => {
    if (opt.value === detectType) {
      return;
    }
    rememberCurrentModelState();
    const restored = resolveModelState(opt.value);
    lastDetectTypeBySupportRef.current[supportDetect] = opt.value;
    update({
      detectType: opt.value,
      ...restored,
    });
  };

  const onHyperParamsChange = (params: Alert4MLQuery['hyperParams']) => {
    if (params) {
      update({ hyperParams: params });
    }
  };

  const onDetectIntervalChange = (opt: ComboboxOption<number>) => {
    const ms = typeof opt.value === 'number' ? opt.value : 60_000;
    update({
      detectIntervalMs: ms,
    });
  };

  const detectIntervalOptions: Array<ComboboxOption<number>> = useMemo(
    () =>
      DETECT_INTERVAL_OPTIONS.map((o) => ({
        label: o.label ?? String(o.value),
        value: o.value as number,
        description: o.description,
      })),
    []
  );

  const historyDurationMs = historyTimeRange?.durationMs ?? DEFAULT_TIME_RANGE.durationMs;

  const settings = { ...DEFAULT_KMEANS_PARAMS, ...(hyperParams as KmeansParams) };
  const minimumHistoryMs =
    1000 *
    ((settings.trainWindowSecs ?? 21600) +
      (settings.retrainEverySecs ?? 10800) * (settings.maxModels ?? 18) +
      (settings.v2?.profile === 'seasonal' ? 86400 : 0));

  const historyTimeRangeOptions: Array<ComboboxOption<number>> = useMemo(() => {
    const presets = HISTORY_TIME_RANGE_OPTIONS.map((o) => ({
      label: o.label ?? String(o.value),
      value: o.value as number,
      description: o.description,
    }));
    // Saved dashboards may carry a duration that isn't in the preset list —
    // keep it selectable so the Combobox still shows the current value.
    if (!presets.some((o) => o.value === historyDurationMs)) {
      const hours = historyDurationMs / (60 * 60 * 1000);
      const label =
        hours >= 24
          ? `Custom (${(hours / 24).toFixed(hours % 24 === 0 ? 0 : 1)}d)`
          : hours >= 1
          ? `Custom (${hours % 1 === 0 ? hours : hours.toFixed(1)}h)`
          : `Custom (${Math.round(historyDurationMs / 60000)}m)`;
      presets.unshift({ label, value: historyDurationMs, description: 'Previously saved duration' });
    }
    return presets;
  }, [historyDurationMs]);

  const onHistoryDurationChange = (opt: ComboboxOption<number>) => {
    const durationMs = typeof opt.value === 'number' ? opt.value : 0;
    if (durationMs <= 0) {
      return;
    }
    const next: HistoryDuration = { durationMs };
    update({ historyTimeRange: next });
  };

  return (
    <>
      {detectType === LEGACY_FUNNEL_DETECT_TYPE && (
        <QueryNotice title="Funnel has been removed" variant="warning">
          <Stack direction="column" gap={1}>
            <span>
              Migrate this saved query to K-means. Its targets, labels, and output settings are retained; obsolete
              Funnel parameters are replaced and a new model starts at a fixed one-minute detection interval.
            </span>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => onDetectTypeChange({ label: 'K-means', value: Alert4MLDetectType.Kmeans })}
            >
              Migrate to K-means
            </Button>
          </Stack>
        </QueryNotice>
      )}
      <Stack gap={1} wrap="wrap">
        <InlineField label="Support Detect" labelWidth={16}>
          <Combobox
            options={supportDetectComboboxOptions}
            onChange={(opt) => onSupportDetectChange(opt)}
            value={supportDetect || null}
            width={24}
          />
        </InlineField>
        <InlineField label="Detect Types" labelWidth={14} disabled={detectTypeComboboxOptions.length === 0}>
          <Combobox
            options={detectTypeComboboxOptions}
            onChange={(opt) => onDetectTypeChange(opt)}
            value={detectType || null}
            width={24}
          />
        </InlineField>
      </Stack>
      <InlineField label="History TimeRange" labelWidth={20} tooltip="Training history before each model anchor.">
        <Combobox
          options={historyTimeRangeOptions}
          onChange={onHistoryDurationChange}
          value={historyDurationMs}
          width={28}
        />
      </InlineField>
      {detectType === Alert4MLBaselineDetectType.Dynamics &&
        !(hyperParams as DynamicsParams)?.timeStack &&
        ((hyperParams as DynamicsParams)?.trend ?? 'weekly') === 'weekly' &&
        historyDurationMs < 7 * 86400000 && (
          <div role="status">
            Weekly needs matching weekdays. Use at least 7 days of history to avoid missing decisions.
          </div>
        )}
      {detectType === Alert4MLDetectType.Kmeans && historyDurationMs < minimumHistoryMs && (
        <div role="status">
          K-means extends this history to {Number((minimumHistoryMs / 3600000).toFixed(2))} h for the selected training
          windows, plus 8 context points.
        </div>
      )}
      <Stack gap={1} wrap="wrap" alignItems="center">
        <InlineField
          label="Detect Interval"
          labelWidth={16}
          tooltip="All detectors use this fixed step. Panel zoom only changes display aggregation."
        >
          <Combobox
            options={detectIntervalOptions}
            onChange={onDetectIntervalChange}
            value={query.detectIntervalMs || 60_000}
            width={18}
          />
        </InlineField>
        {query.targets.some((t) => t.datasource?.type === 'prometheus') && (
          <InlineField
            label="Scrape interval"
            tooltip="Used for Prometheus rate windows. Min step takes priority. Auto reads the datasource setting."
          >
            <Combobox<number>
              options={[
                { label: 'Auto', value: 0 },
                { label: '5s', value: 5000 },
                { label: '10s', value: 10000 },
                ...detectIntervalOptions,
              ]}
              value={query.scrapeIntervalMs ?? 0}
              onChange={({ value }) => update({ scrapeIntervalMs: value || undefined })}
              width={18}
            />
          </InlineField>
        )}
      </Stack>
      <Collapse
        label="Hyperparameter Settings"
        isOpen={isHyperParamsOpen}
        onToggle={() => setIsHyperParamsOpen((prev) => !prev)}
        collapsible
      >
        {detectType === Alert4MLBaselineDetectType.Dynamics && (
          <Dynamics
            historyDurationMs={historyDurationMs}
            detectIntervalMs={query.detectIntervalMs || 60_000}
            params={(hyperParams as DynamicsParams) || LEGACY_DYNAMICS_PARAMS}
            onParamsChange={(params) => params && onHyperParamsChange(params)}
          />
        )}
        {detectType === Alert4MLDetectType.Kmeans && (
          <Kmeans
            params={(hyperParams as KmeansParams) || DEFAULT_KMEANS_PARAMS}
            onParamsChange={(params) => params && onHyperParamsChange(params)}
          />
        )}
        {detectType === Alert4MLDetectType.Forecast && (
          <Forecast
            params={(hyperParams as ForecastParams) || DEFAULT_FORECAST_PARAMS}
            onParamsChange={(params) => params && onHyperParamsChange(params)}
          />
        )}
      </Collapse>
    </>
  );
}

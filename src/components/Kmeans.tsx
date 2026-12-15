import React, { ChangeEvent } from 'react';
import { Combobox, InlineField, InlineSwitch, Input, Stack } from '@grafana/ui';

import { DEFAULT_KMEANS_PARAMS, DEFAULT_KMEANS_V2, KmeansParams, KmeansV2Params } from '../types';

interface Props {
  params: KmeansParams;
  onParamsChange: (params: KmeansParams) => void;
}

export const Kmeans: React.FC<Props> = ({ params, onParamsChange }) => {
  // Saved V2 queries without noiseFilter retain their previous decisions.
  const v2 = { ...DEFAULT_KMEANS_V2, noiseFilter: false, ...params.v2 };
  const updateV2 = (patch: Partial<KmeansV2Params>) => onParamsChange({ ...params, v2: { ...v2, ...patch } });
  const control = (
    label: string,
    key: 'confirmPoints' | 'windowPoints' | 'recoveryPoints' | 'quorumPercent' | 'smoothing' | 'cusumLimit',
    min: number,
    max: number | undefined,
    step = 1
  ) => (
    <InlineField label={label}>
      <Input
        type="number"
        min={min}
        max={max}
        step={step}
        value={v2[key]}
        onChange={(event) => {
          const n = event.currentTarget.valueAsNumber;
          if (Number.isFinite(n)) {
            updateV2({ [key]: n });
          }
        }}
      />
    </InlineField>
  );
  const numberChange =
    (key: keyof KmeansParams, integer = true) =>
    (event: ChangeEvent<HTMLInputElement>) => {
      const value = integer ? Number.parseInt(event.target.value, 10) : Number.parseFloat(event.target.value);
      if (Number.isFinite(value)) {
        onParamsChange({ ...params, [key]: value });
      }
    };

  return (
    <Stack direction="column" gap={1}>
      <InlineField
        label="Anomaly threshold"
        tooltip="Inclusive 0–100 score threshold. Legacy requires every active model to reach it. Changing the threshold does not retrain models."
      >
        <Input
          type="number"
          min={0}
          max={100}
          value={params.anomalyThreshold ?? DEFAULT_KMEANS_PARAMS.anomalyThreshold}
          onChange={numberChange('anomalyThreshold', false)}
        />
      </InlineField>
      <InlineField label="Models" tooltip="Number of staggered training windows per series.">
        <Input
          type="number"
          min={1}
          value={params.maxModels ?? DEFAULT_KMEANS_PARAMS.maxModels}
          onChange={numberChange('maxModels')}
        />
      </InlineField>
      <InlineField
        label="Models for alert"
        tooltip="Minimum for full readiness. Partial alerts require an explicit V2 opt-in."
      >
        <Input
          type="number"
          min={1}
          value={params.minModelsForAlert ?? DEFAULT_KMEANS_PARAMS.minModelsForAlert}
          onChange={numberChange('minModelsForAlert')}
        />
      </InlineField>
      <InlineField label="Train window (s)">
        <Input
          type="number"
          min={1}
          value={params.trainWindowSecs ?? DEFAULT_KMEANS_PARAMS.trainWindowSecs}
          onChange={numberChange('trainWindowSecs')}
        />
      </InlineField>
      <InlineField label="Retrain spacing (s)">
        <Input
          type="number"
          min={1}
          value={params.retrainEverySecs ?? DEFAULT_KMEANS_PARAMS.retrainEverySecs}
          onChange={numberChange('retrainEverySecs')}
        />
      </InlineField>
      <InlineField
        label="K-means V2"
        tooltip="Experimental. Enabling V2 changes scores and alert decisions. Validate against your own data first."
      >
        <InlineSwitch
          aria-label="K-means V2"
          value={Boolean(params.v2)}
          onChange={(event) => {
            const { v2: previous, ...legacy } = params;
            onParamsChange(event.currentTarget.checked ? { ...legacy, v2: previous ?? DEFAULT_KMEANS_V2 } : legacy);
          }}
        />
      </InlineField>
      {params.v2 && (
        <>
          <InlineField
            label="Feature profile"
            tooltip="Seasonal compares against the same time yesterday and needs 24 extra hours of history."
          >
            <Combobox<KmeansV2Params['profile']>
              width={28}
              value={v2.profile}
              options={[
                { value: 'legacy', label: 'Differences' },
                { value: 'balanced', label: 'Balanced' },
                { value: 'seasonal', label: 'Seasonal (24 h)' },
              ]}
              onChange={({ value }) => updateV2({ profile: value, ...(value === 'legacy' ? { cusumLimit: 0 } : {}) })}
            />
          </InlineField>
          <InlineField
            label="Distance scoring"
            tooltip="Adaptive uses MAD for fewer than 100 sampled vectors and percentile scoring otherwise."
          >
            <Combobox<KmeansV2Params['scoring']>
              width={28}
              value={v2.scoring}
              options={[
                { value: 'legacy', label: 'Min–max' },
                { value: 'percentile', label: 'Percentile' },
                { value: 'mad', label: 'Median and MAD' },
                { value: 'adaptive', label: 'Adaptive' },
              ]}
              onChange={({ value }) => updateV2({ scoring: value })}
            />
          </InlineField>
          <InlineField label="Model voting" tooltip="Weighted votes use each training window’s coverage.">
            <Combobox<KmeansV2Params['vote']>
              width={28}
              value={v2.vote}
              options={[
                { value: 'unanimous', label: 'Unanimous' },
                { value: 'majority', label: 'Strict majority' },
                { value: 'quorum', label: 'Quorum' },
                { value: 'percentile', label: 'Interpolated rank' },
                { value: 'weighted', label: 'Weighted quorum' },
              ]}
              onChange={({ value }) => updateV2({ vote: value })}
            />
          </InlineField>
          {v2.vote !== 'majority' && v2.vote !== 'unanimous' && control('Required share (%)', 'quorumPercent', 1, 100)}
          {v2.profile !== 'legacy' && (
            <InlineField
              label="Reduce false positives"
              tooltip="Suppress repeated daily patterns and sustained changes in baseline. This can delay or miss real incidents."
            >
              <InlineSwitch
                aria-label="Reduce false positives"
                value={v2.noiseFilter}
                onChange={(event) => updateV2({ noiseFilter: event.currentTarget.checked })}
              />
            </InlineField>
          )}
          <InlineField
            label="Allow partial alerts"
            tooltip="Permit valid signals with at least two thirds of the required model count."
          >
            <InlineSwitch
              value={v2.partialReady}
              onChange={(event) => updateV2({ partialReady: event.currentTarget.checked })}
            />
          </InlineField>
          <div>
            Confirmation applies within this query and resets after a gap. Grafana pending time applies separately.
          </div>
          {control('Window points', 'windowPoints', 1, 4096)}
          {control('Required hits', 'confirmPoints', 1, v2.windowPoints)}
          {control('Recovery points', 'recoveryPoints', 1, 4096)}
          {control('Smoothing (1 = off)', 'smoothing', 0.01, 1, 0.01)}
          {v2.profile !== 'legacy' && control('CUSUM limit (0 = off)', 'cusumLimit', 0, undefined, 0.5)}
        </>
      )}
      <InlineField label="Persist models">
        <InlineSwitch
          value={params.persistModel ?? DEFAULT_KMEANS_PARAMS.persistModel}
          onChange={(event) => onParamsChange({ ...params, persistModel: event.currentTarget.checked })}
        />
      </InlineField>
    </Stack>
  );
};

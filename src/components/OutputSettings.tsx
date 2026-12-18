import React, { useMemo } from 'react';
import { Stack, Combobox, InlineField, Input, type ComboboxOption } from '@grafana/ui';
import { QueryNotice } from './QueryNotice';
import { CoreApp } from '@grafana/data';
import { DataQuery } from '@grafana/schema';
import { Alert4MLOutputMode, OUTPUT_MODE_OPTIONS } from '../types';
import type { EditorProps, UpdateQuery } from './QueryEditorv2';

export function OutputSettings({
  query,
  queries,
  app,
  update,
}: Pick<EditorProps, 'query' | 'queries' | 'app'> & { update: UpdateQuery }) {
  const isAlerting = app === CoreApp.UnifiedAlerting || app === CoreApp.CloudAlerting;
  const outputMode = query.outputMode ?? Alert4MLOutputMode.Visualization;
  const onOutputModeChange = (opt: ComboboxOption<Alert4MLOutputMode>) => {
    update({
      outputMode: opt.value,
      // Once a query uses the explicit output contract, do not also apply the
      // legacy points-only switch persisted by older dashboard versions.
      showAnomalyPoints: false,
    });
  };

  const onSeriesLabelChange = (value: string) => {
    update({ seriesLabel: value.trim() || undefined });
  };

  const outputModeOptions: Array<ComboboxOption<Alert4MLOutputMode>> = useMemo(
    () =>
      OUTPUT_MODE_OPTIONS.map((o) => ({
        label: o.label ?? String(o.value),
        value: o.value as Alert4MLOutputMode,
        description: o.description,
      })),
    []
  );

  const expressionConsumers = (
    (queries ?? []) as Array<DataQuery & { expression?: string; model?: { expression?: string } }>
  )
    .filter((candidate) => (candidate.expression ?? candidate.model?.expression) === query.refId)
    .map((candidate) => candidate.refId);
  const isDiagnosticOutput = outputMode === Alert4MLOutputMode.Visualization;
  const diagnosticFeedsExpression = isDiagnosticOutput && expressionConsumers.length > 0;

  return (
    <>
      {isAlerting && (
        <QueryNotice
          title={
            diagnosticFeedsExpression
              ? `Visualization query ${query.refId} is connected to an alert expression`
              : isDiagnosticOutput
              ? `Query ${query.refId} is diagnostic only`
              : `Query ${query.refId} is condition-ready`
          }
          variant={diagnosticFeedsExpression ? 'error' : isDiagnosticOutput ? 'warning' : 'success'}
        >
          {diagnosticFeedsExpression ? (
            <>
              Expression {expressionConsumers.join(', ')} reads this multi-frame diagnostic output. Point it at a
              separate Alert signal query instead.
            </>
          ) : isDiagnosticOutput ? (
            <>
              Keep this query out of Reduce and Threshold expressions. Use a separate Alert signal query for the
              condition, and remove this diagnostic query after debugging to avoid repeated detector work.
            </>
          ) : (
            <>
              Use Reduce Last({query.refId}), then Threshold above 0.5. Each labelled series returns 0 or 1 when ready.
              Invalid points are null. Check the No Data policy for empty windows.
            </>
          )}
        </QueryNotice>
      )}
      <Stack gap={1} wrap="wrap">
        {' '}
        <InlineField
          label="Output"
          labelWidth={12}
          tooltip="Visualization returns all chart series. Alert signal returns one 0/1 series per input. Invalid points are null."
        >
          <Combobox width={22} options={outputModeOptions} value={outputMode} onChange={onOutputModeChange} />
        </InlineField>
        <InlineField
          label="Series Label"
          labelWidth={16}
          tooltip="Overrides the series name segment of the result field display names (A-{label}-Pred). Supports {{label}} placeholders resolved per-series from the upstream labels (e.g. {{__name__}}). Leave empty to auto-detect from the upstream frame name or its labels."
        >
          <Input
            width={24}
            placeholder="Auto"
            value={query.seriesLabel || ''}
            onChange={(e) => onSeriesLabelChange(e.currentTarget.value)}
          />
        </InlineField>
      </Stack>
    </>
  );
}

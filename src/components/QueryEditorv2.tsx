import React, { useRef, useMemo, useEffect } from 'react';
import { Stack } from '@grafana/ui';
import { QueryEditorProps } from '@grafana/data';
import { getTemplateSrv } from '@grafana/runtime';
import debounce from 'lodash/debounce';
import { DataSource } from '../datasource';
import { Alert4MLDataSourceOptions, Alert4MLQuery } from '../types';
import { BaseQueryEditor } from './BaseQueryEditor';
import { DetectorStatus } from './DetectorStatus';
import { DetectionSettings } from './DetectionSettings';
import { OutputSettings } from './OutputSettings';
import { normalizeQuery } from './queryDefaults';

export type EditorProps = QueryEditorProps<DataSource, Alert4MLQuery, Alert4MLDataSourceOptions>;
export type UpdateQuery = (patch: Partial<Alert4MLQuery>) => void;

export function QueryEditorv2({ query: saved, onChange, onRunQuery, data, queries, app }: EditorProps) {
  const query = useMemo(() => normalizeQuery(saved), [saved]);
  const run = useRef(onRunQuery);
  useEffect(() => {
    run.current = onRunQuery;
  }, [onRunQuery]);
  const schedule = useMemo(() => debounce(() => run.current(), 200), []);
  useEffect(() => {
    schedule();
    return () => schedule.cancel();
  }, [schedule]);

  const initialized = useRef(false);
  useEffect(() => {
    if (initialized.current) {
      return;
    }
    initialized.current = true;
    onChange({
      ...query,
      uniqueKeys: {
        dashboardUid: getTemplateSrv().replace('${__dashboard.uid}'),
        panelId: data?.request?.panelId || query.uniqueKeys?.panelId || 0,
        seriesRefId: query.refId,
      },
    });
  }, [data, onChange, query, schedule]);

  const update: UpdateQuery = (patch) => {
    onChange({ ...query, ...patch });
    schedule();
  };
  return (
    <Stack direction="column" gap={1}>
      <BaseQueryEditor
        query={query}
        onChange={onChange}
        onRunQuery={() => {
          schedule.cancel();
          onRunQuery();
        }}
      />
      {/* ── Alert4ML Detection Settings ── */}
      <fieldset
        style={{ border: '1px solid rgba(204, 204, 220, 0.15)', borderRadius: 4, padding: '8px 12px', margin: 0 }}
      >
        <legend style={{ fontSize: 14, fontWeight: 500, padding: '0 6px', width: 'auto' }}>Alert4ML Detection</legend>
        <Stack direction="column" gap={1}>
          <DetectorStatus series={data?.series} refId={query.refId} detector={query.detectType} />
          <DetectionSettings query={query} update={update} />
          <OutputSettings query={query} queries={queries} app={app} update={update} />
        </Stack>
      </fieldset>
    </Stack>
  );
}

export default QueryEditorv2;

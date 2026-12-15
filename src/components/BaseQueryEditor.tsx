import React, { useState, useEffect, useMemo, useCallback, useRef } from 'react';
import { InlineField, Stack, Combobox, type ComboboxOption } from '@grafana/ui';
import { DataSourceApi } from '@grafana/data';
import { getDataSourceSrv } from '@grafana/runtime';
import { DataQuery } from '@grafana/schema';
import { ALERT4ML_DATA_SOURCE_TYPE } from '../types';
import type { EditorProps } from './QueryEditorv2';

export function BaseQueryEditor({
  query,
  onChange,
  onRunQuery,
}: Pick<EditorProps, 'query' | 'onChange' | 'onRunQuery'>) {
  // --- Base DataSource nested QueryEditor ---
  const baseDsUid = query.baseDsUid;
  const [baseDsInstance, setBaseDsInstance] = useState<DataSourceApi | null>(null);
  const [NativeQueryEditor, setNativeQueryEditor] = useState<React.ComponentType<any> | null>(null);

  // Cache the rawQuery per dsUid so it can be restored when switching data sources
  const rawQueryCacheRef = useRef<Record<string, Record<string, any>>>({});

  // On init, seed the cache with the saved rawQuery
  useEffect(() => {
    if (baseDsUid && query.rawQuery) {
      rawQueryCacheRef.current[baseDsUid] = query.rawQuery;
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const dataSourceOptions: Array<ComboboxOption<string>> = useMemo(() => {
    return getDataSourceSrv()
      .getList()
      .filter((ds) => ds.type !== ALERT4ML_DATA_SOURCE_TYPE)
      .map((ds) => ({
        label: `${ds.name} (${ds.type})`,
        value: ds.uid,
      }));
  }, []);

  const onBaseDsUidChange = useCallback(
    (option: { label?: string; value: string } | null) => {
      const newUid = option?.value;
      const prevUid = query.baseDsUid;

      // Switching to the same data source — nothing to do
      if (newUid === prevUid) {
        return;
      }

      // Save the current data source's rawQuery into the cache
      if (prevUid && query.rawQuery) {
        rawQueryCacheRef.current[prevUid] = query.rawQuery;
      }

      if (!newUid) {
        // Clear the data source
        onChange({ ...query, scrapeIntervalMs: undefined, baseDsUid: undefined, rawQuery: undefined, targets: [] });
        onRunQuery();
        return;
      }

      // Try to restore the target data source's rawQuery from the cache
      const cachedRawQuery = rawQueryCacheRef.current[newUid];
      if (cachedRawQuery) {
        onChange({
          ...query,
          scrapeIntervalMs: undefined,
          baseDsUid: newUid,
          rawQuery: cachedRawQuery,
          targets: [cachedRawQuery as DataQuery],
        });
      } else {
        onChange({ ...query, scrapeIntervalMs: undefined, baseDsUid: newUid, rawQuery: undefined, targets: [] });
      }
      onRunQuery();
    },
    [query, onChange, onRunQuery]
  );

  useEffect(() => {
    if (!baseDsUid) {
      setBaseDsInstance(null);
      setNativeQueryEditor(null);
      return;
    }

    setBaseDsInstance(null);
    setNativeQueryEditor(null);
    let cancelled = false;
    (async () => {
      try {
        const instance = await getDataSourceSrv().get({ uid: baseDsUid });
        if (cancelled) {
          return;
        }
        setBaseDsInstance(instance);
        const QE = instance.components?.QueryEditor;
        if (QE) {
          setNativeQueryEditor(() => QE);
        } else {
          setNativeQueryEditor(null);
        }
      } catch (err) {
        if (cancelled) {
          return;
        }
        console.error('Failed to load base data source:', err);
        setBaseDsInstance(null);
        setNativeQueryEditor(null);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [baseDsUid]);

  const onRawQueryChange = useCallback(
    (rawQuery: DataQuery) => {
      // Ensure datasource info is attached so Grafana /api/ds/query can route the query
      const enrichedQuery = {
        ...rawQuery,
        datasource: baseDsInstance ? { uid: baseDsInstance.uid, type: baseDsInstance.type } : rawQuery.datasource,
      };
      // Keep the cache in sync
      if (baseDsUid) {
        rawQueryCacheRef.current[baseDsUid] = enrichedQuery;
      }
      onChange({ ...query, rawQuery: enrichedQuery, targets: [enrichedQuery] });
    },
    [query, onChange, baseDsInstance, baseDsUid]
  );

  return (
    <fieldset
      style={{ border: '1px solid rgba(204, 204, 220, 0.15)', borderRadius: 4, padding: '8px 12px', margin: 0 }}
    >
      <legend style={{ fontSize: 14, fontWeight: 500, padding: '0 6px', width: 'auto' }}>Data Source Query</legend>
      <Stack direction="column" gap={1}>
        <InlineField
          label="Base DataSource"
          tooltip="Select the data source whose native query editor will be embedded"
        >
          <Combobox
            isClearable
            width={30}
            options={dataSourceOptions}
            value={baseDsUid ?? null}
            onChange={(opt) => onBaseDsUidChange(opt ? { value: opt.value } : null)}
          />
        </InlineField>
        {NativeQueryEditor && baseDsInstance && (
          <NativeQueryEditor
            datasource={baseDsInstance}
            query={query.rawQuery || { refId: query.refId }}
            onChange={onRawQueryChange}
            onRunQuery={onRunQuery}
          />
        )}
        {baseDsUid && !NativeQueryEditor && !baseDsInstance && (
          <div style={{ color: '#8e8e8e', fontSize: '12px' }}>Loading base data source query editor...</div>
        )}
      </Stack>
    </fieldset>
  );
}

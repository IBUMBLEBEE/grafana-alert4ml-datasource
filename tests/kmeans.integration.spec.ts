import { test, expect } from '@grafana/plugin-e2e';
import type { APIRequestContext, Page } from '@playwright/test';
import {
  ALERT4ML_DS_NAME,
  createAlert4MLDataSource,
  createTestDataSource,
  expandHyperparameterSettings,
  expectQueryBodyHealthy,
  KMEANS_DETECT_LABEL,
  openAlert4MLPanel,
  pluginMetrics,
  selectComboboxByLabel,
  skipWithoutApiToken,
  TESTDATA_DS_NAME,
  waitForDataSourceByName,
} from './helpers/grafana';

type GrafanaDataSource = { uid: string; type: string };

async function datasourceByName(request: APIRequestContext, name: string): Promise<GrafanaDataSource> {
  const response = await request.get(`/api/datasources/name/${encodeURIComponent(name)}`);
  expect(response.ok(), await response.text()).toBeTruthy();
  return (await response.json()) as GrafanaDataSource;
}

test.describe('K-means end-to-end', () => {
  test.beforeEach(({}, testInfo) => {
    const skip = skipWithoutApiToken();
    if (skip) {
      testInfo.skip(true, skip);
    }
  });

  test('K-means query with TestData base returns without plugin errors', async ({
    dashboardPage,
    createDataSource,
    page,
    request,
  }) => {
    test.setTimeout(90_000);
    await createAlert4MLDataSource(createDataSource);
    await waitForDataSourceByName(request, 'alert4ml-e2e');
    await createTestDataSource(createDataSource);
    await waitForDataSourceByName(request, 'testdata-e2e');

    const panelEditPage = await openAlert4MLPanel(page, dashboardPage);
    await panelEditPage.timeRange.set({ from: 'now-3h', to: 'now' });

    await selectComboboxByLabel(page, 'Base DataSource', `${TESTDATA_DS_NAME} (grafana-testdata-datasource)`);
    await expect(page.getByText('Scenario', { exact: true })).toBeVisible({ timeout: 15_000 });
    await selectComboboxByLabel(page, 'Scenario', 'Random Walk');
    await selectComboboxByLabel(page, 'Detect Types', KMEANS_DETECT_LABEL);
    await expandHyperparameterSettings(page);
    await expect(page.getByText('Anomaly threshold')).toBeVisible({ timeout: 15_000 });

    await panelEditPage.setVisualization('Time series');
    const response = await panelEditPage.refreshPanel();
    expect(response.ok(), await response.text()).toBeTruthy();

    expectQueryBodyHealthy(await response.text());
    await expect(panelEditPage.panel.getErrorIcon()).toHaveCount(0);
  });

  test('AlertSignal keeps the fixed one-minute grid when the panel interval is five minutes', async ({
    createDataSource,
    request,
  }) => {
    test.setTimeout(90_000);
    await createAlert4MLDataSource(createDataSource);
    await createTestDataSource(createDataSource);
    await waitForDataSourceByName(request, ALERT4ML_DS_NAME);
    await waitForDataSourceByName(request, TESTDATA_DS_NAME);

    const alert4ml = await datasourceByName(request, ALERT4ML_DS_NAME);
    const base = await datasourceByName(request, TESTDATA_DS_NAME);
    const before = await pluginMetrics(request);
    const now = Math.floor(Date.now() / 60_000) * 60_000;
    const refId = 'A';
    const queryModel = {
      refId,
      datasource: { uid: alert4ml.uid, type: alert4ml.type },
      baseDsUid: base.uid,
      supportDetect: 'machine_learning',
      detectType: 'kmeans',
      hyperParams: {
        trainWindowSecs: 3600,
        retrainEverySecs: 1800,
        maxModels: 2,
        minModelsForAlert: 1,
        anomalyThreshold: 99,
        minTrainVectors: 20,
        maxTrainVectors: 1000,
        maxIterations: 100,
        seed: 827_147,
        persistModel: false,
      },
      targets: [
        {
          refId,
          datasource: { uid: base.uid, type: base.type },
          scenarioId: 'random_walk',
          seriesCount: 1,
        },
      ],
      historyTimeRange: { durationMs: 3 * 60 * 60_000 },
      detectIntervalMs: 60_000,
      outputMode: 'alert_signal',
      uniqueKeys: { dashboardUid: 'kmeans-grid-e2e', panelId: 1, seriesRefId: refId },
      intervalMs: 300_000,
      maxDataPoints: 100,
    };
    const response = await request.post('/api/ds/query', {
      data: {
        from: String(now - 30 * 60_000),
        to: String(now),
        queries: [queryModel],
      },
    });
    expect(response.ok(), await response.text()).toBeTruthy();

    const body = (await response.json()) as {
      results: Record<
        string,
        {
          error?: string;
          frames?: Array<{
            schema: { fields: Array<{ name: string }> };
            data: { values: unknown[][] };
          }>;
        }
      >;
    };
    expect(body.results.A.error).toBeUndefined();
    const frames = body.results.A.frames ?? [];
    expect(frames).toHaveLength(1);
    expect(frames[0].schema.fields.map((field) => field.name)).toEqual(['Time', 'Anomaly']);

    const timestamps = frames[0].data.values[0] as number[];
    const signals = frames[0].data.values[1] as Array<number | null>;
    expect(timestamps.length).toBeGreaterThan(8);
    expect(signals).toHaveLength(timestamps.length);
    expect(signals.every((value) => value === null || value === 0 || value === 1)).toBe(true);
    expect(timestamps.slice(1).every((timestamp, index) => timestamp - timestamps[index] === 60_000)).toBe(true);

    const after = await pluginMetrics(request);
    expect(after('query_duration_seconds_count')).toBeGreaterThan(before('query_duration_seconds_count'));
    expect(after('upstream_duration_seconds_count')).toBeGreaterThan(before('upstream_duration_seconds_count'));
    expect(after('worker_wait_seconds_count')).toBeGreaterThan(before('worker_wait_seconds_count'));

    // The short saved history must be extended for the two training windows.
    const v2Response = await request.post('/api/ds/query', {
      data: {
        from: String(now - 30 * 60_000),
        to: String(now),
        queries: [
          {
            ...queryModel,
            historyTimeRange: { durationMs: 60_000 },
            hyperParams: {
              ...queryModel.hyperParams,
              minModelsForAlert: 2,
              v2: { profile: 'balanced', scoring: 'adaptive', vote: 'quorum', quorumPercent: 75 },
            },
          },
        ],
      },
    });
    expect(v2Response.ok(), await v2Response.text()).toBeTruthy();
    const v2Body = (await v2Response.json()) as typeof body;
    expect(v2Body.results.A.error).toBeUndefined();
    const v2Frames = v2Body.results.A.frames ?? [];
    expect(v2Frames).toHaveLength(1);
    expect(v2Frames[0].data.values[0]).toEqual(timestamps);
    expect(v2Frames[0].data.values[1].some((v) => v === 0 || v === 1)).toBe(true);

    const noDataResponse = await request.post('/api/ds/query', {
      data: {
        from: String(now - 30 * 60_000),
        to: String(now),
        queries: [
          {
            ...queryModel,
            targets: [{ ...queryModel.targets[0], scenarioId: 'no_data_points' }],
            uniqueKeys: { ...queryModel.uniqueKeys, dashboardUid: 'kmeans-nodata-e2e' },
          },
        ],
      },
    });
    expect(noDataResponse.ok(), await noDataResponse.text()).toBeTruthy();
    const noDataBody = (await noDataResponse.json()) as typeof body;
    expect(noDataBody.results.A.error).toBeUndefined();
    expect(noDataBody.results.A.frames ?? []).toHaveLength(0);
  });
});

// TestData repeats this wave from the Unix epoch, independent of the query range.
const minuteWave = Array.from({ length: 239 }, (_, i) => (i < 4 ? 100 : 10 + (i % 13)));

const panelHistoryMs = { kmeans: 3 * 3600000, dynamics: 7 * 86400000, forecast: 7 * 86400000 };

const detectorOptions = {
  kmeans: {
    supportDetect: 'machine_learning',
    hyperParams: {
      anomalyThreshold: 90,
      trainWindowSecs: 3600,
      retrainEverySecs: 10800,
      maxModels: 2,
      minModelsForAlert: 2,
      minTrainVectors: 20,
      maxIterations: 100,
      seed: 42,
      persistModel: false,
      v2: { profile: 'balanced', noiseFilter: true },
    },
  },
  dynamics: { supportDetect: 'baseline', hyperParams: { trend: 'daily' } },
  forecast: {
    supportDetect: 'machine_learning',
    hyperParams: { periods: '1h', numThreads: 1, iterationLimit: 5, seed: 42 },
  },
};

async function createDetectionPanel(
  request: APIRequestContext,
  page: Page,
  detectType: keyof typeof detectorOptions,
  outputMode: 'alert_signal' | 'visualization',
  hyperParams: Record<string, unknown> = detectorOptions[detectType].hyperParams
) {
  const datasource = await datasourceByName(request, ALERT4ML_DS_NAME);
  const base = await datasourceByName(request, TESTDATA_DS_NAME);
  const uid = 'zoom-' + Date.now();
  const target = {
    refId: 'A',
    datasource: base,
    scenarioId: 'predictable_csv_wave',
    csvWave: [
      {
        name: 'cpu',
        timeStep: 60,
        valuesCSV: minuteWave.join(','),
      },
    ],
  };
  const model = {
    refId: 'A',
    baseDsUid: base.uid,
    datasource,
    detectType,
    ...detectorOptions[detectType],
    hyperParams,
    targets: [target],
    historyTimeRange: { durationMs: panelHistoryMs[detectType] },
    detectIntervalMs: 60000,
    outputMode,
    uniqueKeys: { dashboardUid: uid, panelId: 1, seriesRefId: 'A' },
  };
  const panel = {
    id: 1,
    title: 'Zoom',
    type: 'timeseries',
    datasource,
    targets: [model],
    gridPos: { x: 0, y: 0, w: 24, h: 14 },
  };
  const created = await request.post('/api/dashboards/db', {
    data: { dashboard: { uid, title: uid, schemaVersion: 40, panels: [panel] } },
  });
  expect(created.ok()).toBeTruthy();
  const { url } = await created.json();
  const end = Date.UTC(2025, 0, 10, 0, 37);
  async function readPanel(width: number, hours: number) {
    const start = end - hours * 3600000;
    await page.setViewportSize({ width, height: 850 });
    const response = page.waitForResponse(
      (r) => r.url().includes('/api/ds/query') && Boolean(r.request().postData()?.includes(uid))
    );
    await page.goto(url + '?from=' + start + '&to=' + end);
    const res = await response;
    const payload = res.request().postDataJSON();
    const sent = payload.queries[0];
    expect(sent.detectIntervalMs).toBe(60000);
    const result = (await res.json()).results.A;
    expect(result.error).toBeUndefined();
    return { start, sent, frames: result.frames, payload };
  }
  return { uid, model, end, readPanel };
}

for (const detectType of ['kmeans', 'dynamics', 'forecast'] as const) {
  test(
    detectType + ' anomaly markers stay on the original observations in a 30-day auto-interval panel',
    async ({ request, createDataSource, page }) => {
      test.setTimeout(90_000);
      await createAlert4MLDataSource(createDataSource);
      await createTestDataSource(createDataSource);
      const { uid, readPanel } = await createDetectionPanel(request, page, detectType, 'visualization');
      try {
        const { sent, frames, payload } = await readPanel(1540, 30 * 24);
        expect(sent.intervalMs).toBeGreaterThan(sent.detectIntervalMs);
        const fitted = detectType !== 'kmeans';
        expect(frames).toHaveLength(fitted ? 2 : 1);
        const [times, values] = frames[0].data.values as [number[], Array<number | null>];
        const result = frames[fitted ? 1 : 0];
        if (fitted) {
          expect(result.data.values[0]).toEqual(times);
        } else {
          expect(result.schema.fields.map((field: { name: string }) => field.name)).toEqual([
            'Time',
            'value',
            'Anomaly',
          ]);
        }
        expect(result.schema.fields.at(-1).name).toBe('Anomaly');
        const markers = result.data.values.at(-1) as Array<number | null>;
        expect(times.length).toBeLessThan(30 * 24 * 60);
        expect(values).toHaveLength(times.length);
        expect(markers).toHaveLength(times.length);
        expect(markers).toContain(100);
        expect(markers).toContain(null);
        markers.forEach((marker, i) => {
          if (marker != null) {
            const timestamp = times[i];
            expect(values[i], `Line and marker differ at ${timestamp}`).toBe(marker);
            // Both series must retain the raw sample, even if the bucket mean differs.
            expect(marker, `Wrong observation at ${timestamp}`).toBe(
              minuteWave[(timestamp / 60_000) % minuteWave.length]
            );
          }
        });

        if (detectType === 'forecast') {
          // A 30-day request spans multiple upstream blocks. Replaying their
          // partial days must not overwrite the last persisted booster.
          const trained = 'models_total{algorithm="forecast",event="trained"}';
          const reused = 'models_total{algorithm="forecast",event="reused"}';
          const before = await pluginMetrics(request);
          const repeat = await request.post('/api/ds/query', { data: payload });
          const refreshed = (await repeat.json()).results.A;
          expect(refreshed.error).toBeUndefined();
          const after = await pluginMetrics(request);
          expect(after(trained)).toBe(before(trained));
          expect(after(reused)).toBe(before(reused) + 1);
          expect(after('detection_window_hits_total')).toBeGreaterThan(before('detection_window_hits_total'));
          expect(refreshed.frames[0].data.values).toEqual(frames[0].data.values);
          expect(refreshed.frames[1].data.values).toEqual(frames[1].data.values);
        }
      } finally {
        await request.delete('/api/dashboards/uid/' + uid);
      }
    }
  );
}

test('timeStack panel keeps original detection rows as auto interval changes', async ({
  request,
  createDataSource,
  page,
}) => {
  test.setTimeout(90_000);
  await createAlert4MLDataSource(createDataSource);
  await createTestDataSource(createDataSource);
  const { uid, readPanel } = await createDetectionPanel(request, page, 'dynamics', 'visualization', { timeStack: {} });
  try {
    const narrow = await readPanel(650, 24);
    const wide = await readPanel(1800, 24);
    const hour = await readPanel(1200, 1);
    expect(narrow.sent.maxDataPoints).toBeLessThan(wide.sent.maxDataPoints);
    expect(narrow.sent.intervalMs).toBeGreaterThan(wide.sent.intervalMs);
    // Grafana can give even a wide panel fewer than 1440 display points.
    // Request the full detection grid independently of viewport sizing.
    const response = await request.post('/api/ds/query', {
      data: {
        ...wide.payload,
        queries: [{ ...wide.sent, intervalMs: 60000, maxDataPoints: 1440 }],
      },
    });
    expect(response.ok()).toBeTruthy();
    const reference = (await response.json()).results.A;
    expect(reference.error).toBeUndefined();
    const raw = reference.frames[1].data.values as Array<Array<number | null>>;
    expect(raw[0]).toEqual(Array.from({ length: 1440 }, (_, i) => wide.start + i * 60000));
    const full = reference.frames[1].schema.meta.custom.alert4ml;
    expect(full.displayIntervalMs).toBe(60000);
    expect(full.anomalyPoints).toBeGreaterThan(0);
    const summary = narrow.frames[1].schema.meta.custom.alert4ml;
    const wideSummary = wide.frames[1].schema.meta.custom.alert4ml;
    expect(summary.detectIntervalMs).toBe(60000);
    expect(summary.displayIntervalMs).toBeGreaterThan(60000);
    expect(summary.anomalyPoints).toBe(full.anomalyPoints);
    expect(wideSummary.anomalyPoints).toBe(full.anomalyPoints);
    expect(summary.displayPoints).toBeLessThan(wideSummary.displayPoints);
    for (const { frames } of [narrow, wide, hour]) {
      const [times, values] = frames[0].data.values as [number[], number[]];
      expect(times.length).toBeGreaterThan(0);
      const fit = frames[1].data.values as Array<Array<number | null>>;
      const indices = times.map((t) => (t - wide.start) / 60000);
      expect(values).toEqual(indices.map((i) => reference.frames[0].data.values[1][i]));
      expect(fit).toEqual(raw.map((column) => indices.map((i) => column[i])));
    }
  } finally {
    await request.delete('/api/dashboards/uid/' + uid);
  }
});

test('auto interval changes with zoom and width while overlapping K-means signals stay identical', async ({
  request,
  createDataSource,
  page,
}) => {
  test.setTimeout(90_000);
  await createAlert4MLDataSource(createDataSource);
  await createTestDataSource(createDataSource);
  const { uid, model, end, readPanel } = await createDetectionPanel(request, page, 'kmeans', 'alert_signal');
  async function read(width: number, hours: number) {
    const { start, sent, frames } = await readPanel(width, hours);
    expect(frames).toHaveLength(1);
    const [times, flags] = frames[0].data.values as [number[], number[]];
    expect(times).toEqual(Array.from({ length: hours * 60 }, (_, i) => start + i * 60000));
    expect(flags).toHaveLength(times.length);
    expect(flags.every((v) => v === 0 || v === 1)).toBeTruthy();
    return { flags, interval: sent.intervalMs, max: sent.maxDataPoints };
  }
  try {
    const week = await read(1200, 168);
    const narrow = await read(650, 24);
    const wide = await read(1800, 24);
    const hour = await read(1200, 1);
    expect(week.interval).toBeGreaterThan(hour.interval);
    expect(narrow.max).toBeLessThan(wide.max);
    expect(narrow.interval).toBeGreaterThan(wide.interval);
    expect(narrow.flags).toContain(1);
    expect(narrow.flags).toEqual(wide.flags);
    expect(narrow.flags).toEqual(week.flags.slice(-1440));
    expect(hour.flags).toEqual(week.flags.slice(-60));
    // Display aggregation is separate from the grid used by alert rules.
    const chart = await request.post('/api/ds/query', {
      data: {
        from: String(end - 7 * 86400000),
        to: String(end),
        queries: [{ ...model, intervalMs: 600000, maxDataPoints: 1200, outputMode: 'visualization' }],
      },
    });
    const result = (await chart.json()).results.A;
    expect(result.error).toBeUndefined();
    const [time, values, anomalies] = result.frames[0].data.values as [number[], number[], Array<number | null>];
    expect(time.length).toBeLessThanOrEqual(1200);
    expect(time.every((t, i) => i === 0 || t > time[i - 1])).toBeTruthy();
    const weekStart = end - 7 * 86400000;
    anomalies.forEach((marker, i) => {
      if (marker != null) {
        expect(values[i]).toBe(marker);
        expect(week.flags[(time[i] - weekStart) / 60000]).toBe(1);
      }
    });
    const expected = new Set(
      week.flags.flatMap((flag, i) => (flag ? [Math.floor((weekStart + i * 60000) / 600000)] : []))
    );
    expect(new Set(time.flatMap((t, i) => (anomalies[i] != null ? [Math.floor(t / 600000)] : [])))).toEqual(expected);
  } finally {
    await request.delete('/api/dashboards/uid/' + uid);
  }
});

for (const detectType of ['dynamics', 'forecast'] as const) {
  test(
    detectType + ' preserves millisecond timestamps on raw and downsampled anomaly markers',
    async ({ request, createDataSource }) => {
      await createAlert4MLDataSource(createDataSource);
      await createTestDataSource(createDataSource);
      const datasource = await datasourceByName(request, ALERT4ML_DS_NAME);
      const base = await datasourceByName(request, TESTDATA_DS_NAME);
      const step = 300_000;
      const end = Date.UTC(2025, 0, 10, 1);
      const spike = end - step + 500;
      // The spike is 500 ms off-grid. A 2 ms offset also catches loss during conversion through floating-point seconds.
      const rows = Array.from({ length: 4 * 288 }, (_, i) => {
        const time = i === 0 ? spike : end - (i + 1) * step + 2;
        return new Date(time).toISOString() + ',' + (i === 0 ? 1000 : 10 + (i % 13));
      }).reverse();
      const target = {
        refId: 'A',
        datasource: base,
        scenarioId: 'csv_content',
        csvContent: ['Time,cpu', ...rows].join('\n'),
      };
      for (const intervalMs of [step, 6 * step]) {
        const query = {
          refId: 'A',
          datasource,
          baseDsUid: base.uid,
          detectType,
          ...detectorOptions[detectType],
          targets: [target],
          historyTimeRange: { durationMs: 3 * 86400000 },
          detectIntervalMs: step,
          outputMode: 'visualization',
          intervalMs,
          maxDataPoints: 500,
          uniqueKeys: { dashboardUid: 'milliseconds-' + detectType, panelId: 1, seriesRefId: 'A' },
        };
        const res = await request.post('/api/ds/query', {
          data: { from: String(end - 3600000), to: String(end), queries: [query] },
        });
        const result = (await res.json()).results.A;
        expect(result.error).toBeUndefined();
        expect(result.frames).toHaveLength(2);
        const [times, values] = result.frames[0].data.values;
        const [fitTimes, , , , markers] = result.frames[1].data.values;
        expect(fitTimes).toEqual(times);
        if (intervalMs === step) {
          expect(times).toContain(end - 6 * step + 2);
        } else {
          expect(times).toHaveLength(2);
        }
        const index = times.indexOf(spike);
        expect(index).toBeGreaterThanOrEqual(0);
        expect(values[index]).toBe(1000);
        expect(markers[index]).toBe(1000);
      }
    }
  );

  test(
    detectType + ' preserves a fixed grid and aligned display bounds across midnight',
    async ({ request, createDataSource }) => {
      test.setTimeout(90000);
      await createAlert4MLDataSource(createDataSource);
      await createTestDataSource(createDataSource);
      const datasource = await datasourceByName(request, ALERT4ML_DS_NAME);
      const base = await datasourceByName(request, TESTDATA_DS_NAME);
      const end = Date.UTC(2025, 0, 10, 0, 30);
      const target = {
        refId: 'A',
        datasource: base,
        scenarioId: 'predictable_csv_wave',
        csvWave: [
          {
            name: 'cpu',
            timeStep: 300,
            valuesCSV: Array.from({ length: 97 }, (_, i) => (i < 3 ? 200 : 10 + (i % 13))).join(','),
          },
        ],
      };
      async function read(hours: number, intervalMs: number, outputMode = 'alert_signal') {
        const q = {
          refId: 'A',
          baseDsUid: base.uid,
          datasource,
          detectType,
          ...detectorOptions[detectType],
          targets: [target],
          historyTimeRange: { durationMs: 3 * 86400000 },
          detectIntervalMs: 300000,
          outputMode,
          intervalMs,
          maxDataPoints: 500,
          uniqueKeys: { dashboardUid: 'zoom-' + detectType, panelId: 1, seriesRefId: 'A' },
        };
        const res = await request.post('/api/ds/query', {
          data: { from: String(end - hours * 3600000), to: String(end), queries: [q] },
        });
        const result = (await res.json()).results.A;
        expect(result.error).toBeUndefined();
        return result.frames.map((f: { data: { values: number[][] } }) => f.data.values) as number[][][];
      }
      const [day] = await read(24, 1800000);
      const [hour] = await read(1, 1000);
      expect(day[0]).toHaveLength(288);
      expect(day[1]).toContain(1);
      expect(hour).toEqual(day.map((column) => column.slice(-12)));
      const [observed, fit] = await read(24, 1800000, 'visualization');
      expect(fit).toHaveLength(5);
      expect(observed[0]).toEqual(fit[0]);
      expect(fit[0]).toHaveLength(48);
      expect(fit[2].every((v, i) => Number.isFinite(v) && Number.isFinite(fit[3][i]) && v <= fit[3][i])).toBeTruthy();
    }
  );
}

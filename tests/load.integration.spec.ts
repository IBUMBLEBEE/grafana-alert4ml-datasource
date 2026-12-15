import { expect, test } from '@grafana/plugin-e2e';
import type { APIRequestContext } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { ALERT4ML_DATA_SOURCE_TYPE } from '../src/types';
import {
  createTestDataSource,
  GRAFANA_INTERNAL_URL,
  readE2EApiToken,
  TESTDATA_DS_NAME,
  waitForDataSourceByName,
} from './helpers/grafana';

const dbProbe = process.env.ALERT4ML_DB_PROBE;
function archives() {
  return dbProbe ? execFileSync(dbProbe, { encoding: 'utf8' }).split('\n').filter(Boolean) : [];
}

async function datasource(request: APIRequestContext, name: string) {
  await waitForDataSourceByName(request, name);
  const res = await request.get('/api/datasources/name/' + encodeURIComponent(name));
  expect(res.ok()).toBeTruthy();
  const { uid, type } = await res.json();
  return { uid, type };
}

async function metrics(request: APIRequestContext) {
  const res = await request.get('/api/plugins/' + ALERT4ML_DATA_SOURCE_TYPE + '/metrics');
  expect(res.ok()).toBeTruthy();
  const rows = (await res.text()).split('\n');
  return (key: string) => {
    const value = rows.find((x) => x.startsWith('alert4ml_' + key + ' '));
    if (!value) {
      throw new Error('Missing metric ' + key);
    }
    return Number(value.split(' ')[1]);
  };
}

type Source = Awaited<ReturnType<typeof datasource>>;
function workload(request: APIRequestContext, base: Source, seriesCount: number) {
  // Keep this reuse benchmark within one aligned model window. TestData
  // regenerates random observations on every uncached current fetch.
  const now = Math.floor(Date.now() / 3600000) * 3600000;
  const target = { refId: 'A', datasource: base, scenarioId: 'random_walk', seriesCount };
  const model = {
    refId: 'A',
    baseDsUid: base.uid,
    supportDetect: 'machine_learning',
    detectType: 'kmeans',
    hyperParams: {
      trainWindowSecs: 3600,
      retrainEverySecs: 3600,
      maxModels: 2,
      minModelsForAlert: 2,
      minTrainVectors: 20,
      maxIterations: 100,
      seed: 42,
      persistModel: seriesCount === 1,
      v2: { profile: 'balanced', noiseFilter: true },
    },
    targets: [target],
    historyTimeRange: { durationMs: 10800000 },
    detectIntervalMs: 60000,
    outputMode: 'alert_signal',
    intervalMs: 60000,
    maxDataPoints: 100,
  };
  return async (source: Source, panelId: number) => {
    const uniqueKeys = { dashboardUid: 'load-' + now, panelId, seriesRefId: 'A' };
    const start = performance.now();
    const res = await request.post('/api/ds/query', {
      data: { from: String(now - 3600000), to: String(now), queries: [{ ...model, datasource: source, uniqueKeys }] },
    });
    const duration = performance.now() - start;
    try {
      if (!res.ok()) {
        throw new Error('Grafana query failed ' + res.status());
      }
      const result = (await res.json()).results.A;
      if (result.error || result.frames?.length !== seriesCount) {
        throw new Error(result.error || 'Missing series');
      }
      for (const frame of result.frames) {
        const [times, signals] = frame.data.values as [number[], Array<number | null>];
        if (
          times.length < 60 ||
          times.length !== signals.length ||
          !signals.some((v) => v === 0 || v === 1) ||
          !times.every((t, i) => i === 0 || t - times[i - 1] === 60000) ||
          !signals.every((v) => v === null || v === 0 || v === 1)
        ) {
          throw new Error('Invalid or entirely unavailable K-means signal');
        }
      }
      return duration;
    } finally {
      await res.dispose();
    }
  };
}

const misses = 'history_lookups_total{result="miss"}';
const covers = 'history_lookups_total{result="cover"}';
const reused = 'models_total{algorithm="kmeans",event="reused"}';
const trained = 'models_total{algorithm="kmeans",event="trained"}';

test('concurrent datasources isolate identical history and model keys', async ({ request, createDataSource }) => {
  const apiToken = readE2EApiToken();
  expect(Boolean(apiToken)).toBe(true);
  await createTestDataSource(createDataSource);
  const base = await datasource(request, TESTDATA_DS_NAME);
  const sources: Source[] = [];
  for (const name of ['scope-a', 'scope-b']) {
    await createDataSource({
      name,
      type: ALERT4ML_DATA_SOURCE_TYPE,
      jsonData: {
        url: GRAFANA_INTERNAL_URL,
        trialMode: !dbProbe,
        ...(dbProbe && {
          pgHost: process.env.PGHOST,
          pgPort: Number(process.env.PGPORT || 5432),
          pgUser: process.env.PGUSER,
          pgDatabase: process.env.PGDATABASE,
        }),
      },
      secureJsonData: { apiToken, ...(dbProbe && { pgPassword: process.env.PGPASSWORD || '' }) },
    });
    sources.push(await datasource(request, name));
  }
  const query = workload(request, base, 1);
  const before = await metrics(request);
  const existing = new Set(archives());
  // The two requests differ only in the Alert4ML datasource identity.
  await Promise.all(sources.map((source) => query(source, 1)));
  const cold = await metrics(request);
  expect(cold(misses) - before(misses)).toBe(2);
  expect(cold(trained) - before(trained)).toBe(2);
  if (dbProbe) {
    const added = archives().filter((key) => !existing.has(key));
    expect(added).toHaveLength(2);
    const [a, b] = added.map((key) => key.split(':kmeans:v3:'));
    expect(a[0]).not.toEqual(b[0]);
    expect(a[1]).toBeTruthy();
    expect(a[1]).toEqual(b[1]);
  }
  await Promise.all(Array.from({ length: 16 }, (_, i) => query(sources[i % 2], 1)));
  const hot = await metrics(request);
  expect(hot(trained)).toBe(cold(trained));
  expect(hot(reused) - cold(reused)).toBe(16);
  expect(hot(misses)).toBe(cold(misses));
});

function pluginMemory() {
  const parent = process.env.ALERT4ML_GRAFANA_PID!;
  const children = execFileSync('ps', ['--ppid', parent, '-o', 'pid=,comm='], { encoding: 'utf8' });
  const pid = children.match(/^\s*(\d+)\s+gpx_alert4ml/m)?.[1];
  if (!pid) {
    throw new Error('Grafana backend plugin process missing');
  }
  const status = readFileSync('/proc/' + pid + '/status', 'utf8');
  return {
    pid,
    peakKiB: Number(status.match(/VmHWM:\s+(\d+) kB/)?.[1]),
    rssKiB: Number(status.match(/VmRSS:\s+(\d+) kB/)?.[1]),
  };
}

test('concurrent Grafana queries stay within RSS, throughput, latency and cache budgets', async ({
  request,
  createDataSource,
}) => {
  test.skip(!process.env.ALERT4ML_GRAFANA_PID, 'Requires local Linux Grafana started by the CI runner');
  test.setTimeout(120000);
  await createTestDataSource(createDataSource);
  const base = await datasource(request, TESTDATA_DS_NAME);
  const name = 'load-rss';
  await createDataSource({
    name,
    type: ALERT4ML_DATA_SOURCE_TYPE,
    jsonData: { url: GRAFANA_INTERNAL_URL, trialMode: true },
    secureJsonData: { apiToken: readE2EApiToken() },
  });
  const source = await datasource(request, name);
  const query = workload(request, base, 100);
  const batch = () => Promise.all(Array.from({ length: 32 }, (_, i) => query(source, (i % 8) + 1)));
  const cold = await metrics(request);
  await batch();
  const warm = pluginMemory();
  const before = await metrics(request);
  expect(before(misses) - cold(misses)).toBe(1);
  const times: number[] = [];
  const start = performance.now();
  for (let i = 0; i < 10; i++) {
    times.push(...(await batch()));
  }
  const qps = (times.length * 1000) / (performance.now() - start);
  const end = pluginMemory();
  const after = await metrics(request);
  times.sort((a, b) => a - b);
  const p95 = times[Math.ceil(times.length * 0.95) - 1];
  const p99 = times[Math.ceil(times.length * 0.99) - 1];
  const hits = after(covers) - before(covers);
  const miss = after(misses) - before(misses);
  const partial = 'history_lookups_total{result="partial"}';
  // Followers share the leader's result. Count the actual cache lookups only.
  const hitRate = hits / (hits + miss + after(partial) - before(partial));
  const modelHits = after(reused) - before(reused);
  console.log(JSON.stringify({ warm, end, qps, p95, p99, hits, miss, hitRate, modelHits }));
  expect(end.pid).toBe(warm.pid);
  expect(end.peakKiB).toBeGreaterThan(0);
  expect(end.peakKiB).toBeLessThan(256 * 1024);
  expect(end.rssKiB - warm.rssKiB).toBeLessThan(96 * 1024);
  expect(after('query_memory_bytes')).toBe(0);
  expect(after('history_cache_bytes')).toBeLessThanOrEqual(64 * 1024 * 1024);
  expect(hitRate).toBeGreaterThanOrEqual(0.98);
  expect(modelHits).toBeGreaterThanOrEqual(times.length * 100 * 0.98);
  expect(qps).toBeGreaterThan(10);
  expect(p95).toBeLessThan(3000);
  expect(p99).toBeLessThan(5000);
});

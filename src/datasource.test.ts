import { CoreApp } from '@grafana/data';

import { DataSource, interpolateTargets } from './datasource';
import { Alert4MLDetectType, Alert4MLOutputMode, DEFAULT_KMEANS_PARAMS } from './types';

describe('DataSource default query', () => {
  it.each([CoreApp.UnifiedAlerting, CoreApp.CloudAlerting])('defaults %s queries to a finite alert signal', (app) => {
    const query = DataSource.prototype.getDefaultQuery(app);

    expect(query.outputMode).toBe(Alert4MLOutputMode.AlertSignal);
    expect(query.detectType).toBe(Alert4MLDetectType.Kmeans);
    expect(query.detectIntervalMs).toBe(60_000);
    expect(query.hyperParams).toMatchObject(DEFAULT_KMEANS_PARAMS);
  });

  it.each([CoreApp.Dashboard, CoreApp.Explore, CoreApp.PanelEditor])(
    'defaults %s queries to visualization output',
    (app) => {
      const query = DataSource.prototype.getDefaultQuery(app);

      expect(query.outputMode).toBe(Alert4MLOutputMode.Visualization);
      expect(query.hyperParams).toMatchObject(DEFAULT_KMEANS_PARAMS);
    }
  );

  it('returns fresh nested defaults for every query', () => {
    const first = DataSource.prototype.getDefaultQuery(CoreApp.Dashboard);
    const second = DataSource.prototype.getDefaultQuery(CoreApp.Dashboard);

    expect(first).not.toBe(second);
    expect(first.hyperParams).not.toBe(second.hyperParams);
    expect(first.historyTimeRange).not.toBe(second.historyTimeRange);
    expect(first.uniqueKeys).not.toBe(second.uniqueKeys);
    expect(first.targets).not.toBe(second.targets);
  });
});

it('defers detector macros while expanding dashboard variables', () => {
  const expr =
    'rate(x{job="$job"}[$__rate_interval]) / ${__interval_ms} $__interval ${__rate_interval_ms} $__interval_extra';
  const actual = interpolateTargets(expr, (s) => s.replace('$job', 'db').replace(/\$\{?__\w+\}?/g, 'panel'));
  expect(actual).toBe('rate(x{job="db"}[$__rate_interval]) / ${__interval_ms} $__interval ${__rate_interval_ms} panel');
});

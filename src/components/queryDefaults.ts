import {
  Alert4MLBaselineDetectType,
  Alert4MLDetectType,
  Alert4MLQuery,
  Alert4MLSupportDetect,
  DEFAULT_BASELINE_HISTORY,
  DEFAULT_DYNAMICS_PARAMS,
  LEGACY_DYNAMICS_PARAMS,
  DEFAULT_FORECAST_PARAMS,
  ForecastParams,
  DEFAULT_KMEANS_HISTORY,
  DEFAULT_KMEANS_PARAMS,
} from '../types';

export function normalizeForecastParams({ nlags, ...params }: ForecastParams): ForecastParams {
  return nlags == null ? params : { ...params, nLags: params.nLags ?? nlags };
}

export function modelDefaults(type: string) {
  if (type === Alert4MLBaselineDetectType.Dynamics) {
    return {
      detectIntervalMs: 60_000,
      hyperParams: { ...DEFAULT_DYNAMICS_PARAMS, timeStack: { ...DEFAULT_DYNAMICS_PARAMS.timeStack } },
      historyTimeRange: { ...DEFAULT_BASELINE_HISTORY },
    };
  }
  if (type === Alert4MLDetectType.Forecast) {
    return {
      detectIntervalMs: 60_000,
      hyperParams: { ...DEFAULT_FORECAST_PARAMS },
      historyTimeRange: { ...DEFAULT_BASELINE_HISTORY },
    };
  }
  return {
    detectIntervalMs: 60000,
    hyperParams: { ...DEFAULT_KMEANS_PARAMS },
    historyTimeRange: { ...DEFAULT_KMEANS_HISTORY },
  };
}

// Keep saved output/legacy flags intact. New alert queries get their signal
// mode from DataSource.getDefaultQuery before entering the editor.
export function normalizeQuery(query: Alert4MLQuery): Alert4MLQuery {
  const detectType =
    query.detectType ||
    (query.supportDetect === Alert4MLSupportDetect.Baseline
      ? Alert4MLBaselineDetectType.Dynamics
      : Alert4MLDetectType.Kmeans);
  const defaults = modelDefaults(detectType);
  // Only a new selection of Baseline opts into timeStack. A saved Dynamics
  // query may have relied on the backend defaults without any hyperParams.
  const hyperParams =
    query.hyperParams ??
    (detectType === Alert4MLBaselineDetectType.Dynamics ? { ...LEGACY_DYNAMICS_PARAMS } : defaults.hyperParams);
  return {
    ...query,
    detectType,
    supportDetect:
      query.supportDetect ||
      (detectType === Alert4MLBaselineDetectType.Dynamics
        ? Alert4MLSupportDetect.Baseline
        : Alert4MLSupportDetect.MachineLearning),
    hyperParams:
      detectType === Alert4MLDetectType.Forecast ? normalizeForecastParams(hyperParams as ForecastParams) : hyperParams,
    historyTimeRange: query.historyTimeRange ?? defaults.historyTimeRange,
    targets: query.targets ?? [],
    detectIntervalMs: query.detectIntervalMs || 60_000,
  };
}

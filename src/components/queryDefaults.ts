import {
  Alert4MLBaselineDetectType,
  Alert4MLDetectType,
  Alert4MLQuery,
  Alert4MLSupportDetect,
  DEFAULT_BASELINE_HISTORY,
  DEFAULT_DYNAMICS_PARAMS,
  DEFAULT_FORECAST_PARAMS,
  DEFAULT_KMEANS_HISTORY,
  DEFAULT_KMEANS_PARAMS,
} from '../types';

export function modelDefaults(type: string) {
  if (type === Alert4MLBaselineDetectType.Dynamics) {
    return {
      detectIntervalMs: undefined,
      hyperParams: { ...DEFAULT_DYNAMICS_PARAMS },
      historyTimeRange: { ...DEFAULT_BASELINE_HISTORY },
    };
  }
  if (type === Alert4MLDetectType.Forecast) {
    return {
      detectIntervalMs: undefined,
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
  return {
    ...query,
    detectType,
    supportDetect:
      query.supportDetect ||
      (detectType === Alert4MLBaselineDetectType.Dynamics
        ? Alert4MLSupportDetect.Baseline
        : Alert4MLSupportDetect.MachineLearning),
    hyperParams: query.hyperParams ?? defaults.hyperParams,
    historyTimeRange: query.historyTimeRange ?? defaults.historyTimeRange,
    targets: query.targets ?? [],
    detectIntervalMs:
      detectType === Alert4MLDetectType.Kmeans ? query.detectIntervalMs || 60_000 : query.detectIntervalMs,
  };
}

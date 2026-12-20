import React from 'react';
import type { DataFrame } from '@grafana/data';

interface DetectorMetadata {
  algorithm: string;
  readiness: string;
  reason?: string;
  activeModels: number;
  requiredModels: number;
  points: number;
  validPoints: number;
  detectIntervalMs?: number;
  displayIntervalMs?: number;
  displayPoints?: number;
  anomalyPoints?: number;
  observedIntervals?: number;
  expectedIntervals?: number;
  firstValidMs?: number | null;
  forecast?: {
    nLags?: number;
    lagReference?: string;
    intervalMode?: string;
    intervalSigma?: number;
    adaptivePath?: string;
    conformal?: {
      coverage: number;
      fallback: boolean;
      trees: number;
      learningRate: number;
      onlineUpdates: number;
      driftEvents: number;
      driftActive: boolean;
      horizons: Array<{ buckets: number; radius: number; prediction?: number | null; observed?: number | null }>;
    };
    patternsEnabled?: boolean;
    shiftsEnabled?: boolean;
    freezesEnabled?: boolean;
    latestPattern?: string;
    historyPoints: number;
    usableHistory: number;
    periodPairs: Array<[number, number]>;
    calibrationEnabled: boolean;
    calibrationPoints: number;
    holdoutMae?: number;
    previousValueMae?: number;
  };
}

function stepLabel(ms: number) {
  if (ms % 3600000 === 0) {
    return `${ms / 3600000}h`;
  }
  if (ms % 60000 === 0) {
    return `${ms / 60000}m`;
  }
  return ms % 1000 === 0 ? `${ms / 1000}s` : `${ms}ms`;
}

export function DetectorStatus({ series, refId, detector }: { series?: DataFrame[]; refId: string; detector: string }) {
  const statuses = series?.flatMap((frame, index) => {
    const info = frame.meta?.custom?.alert4ml as DetectorMetadata | undefined;
    if (frame.refId !== refId || !info || info.algorithm !== detector) {
      return [];
    }
    const { forecast } = info;
    const parts = [
      info.readiness.replace(/_/g, ' '),
      detector === 'kmeans' && `${info.activeModels}/${info.requiredModels} models`,
      `${info.validPoints}/${info.points} valid points`,
      info.firstValidMs != null && `first valid ${new Date(info.firstValidMs).toISOString()}`,
      info.reason,
    ];
    if (info.detectIntervalMs && info.displayIntervalMs) {
      parts.push(
        `Detect ${stepLabel(info.detectIntervalMs)} · Display ${stepLabel(info.displayIntervalMs)}`,
        info.displayPoints != null && `${info.displayPoints} displayed points`,
        info.anomalyPoints != null && `${info.anomalyPoints} raw anomaly points`
      );
      if (
        info.observedIntervals != null &&
        info.expectedIntervals != null &&
        info.observedIntervals < info.expectedIntervals
      ) {
        parts.push(
          `${info.observedIntervals}/${info.expectedIntervals} intervals with data · Check source resolution or gaps`
        );
      }
    }
    if (forecast) {
      const model = forecast.conformal;
      if (model?.fallback) {
        parts.push(
          forecast.intervalMode === 'standard'
            ? 'Signed 2σ fallback · insufficient calibration history'
            : 'Adaptive fallback · short history or sparse counts'
        );
      } else if (model) {
        parts.push(
          `${(model.coverage * 100).toFixed(1)}% target coverage`,
          `${model.trees} trees · learning rate ${model.learningRate}`,
          `${model.onlineUpdates} online updates · ${model.driftEvents} drift events`,
          model.driftActive && 'fast adaptation active',
          ...model.horizons.map((h) =>
            h.prediction == null
              ? `${h.buckets}-bucket forecast pending`
              : `${h.buckets}-bucket forecast ${h.prediction.toPrecision(4)} ± ${h.radius.toPrecision(4)}`
          )
        );
      }
      parts.push(
        forecast.nLags != null && `${forecast.nLags} lag features`,
        forecast.lagReference,
        forecast.intervalMode && `${forecast.intervalMode} interval`,
        forecast.intervalSigma != null && `σ ${forecast.intervalSigma.toPrecision(4)}`,
        forecast.adaptivePath,
        (forecast.shiftsEnabled ?? forecast.patternsEnabled) && 'shift detection on',
        (forecast.freezesEnabled ?? forecast.patternsEnabled) && 'freeze detection on',
        forecast.latestPattern && `latest point · ${forecast.latestPattern}`,
        `${forecast.usableHistory}/${forecast.historyPoints} usable history points`,
        ...forecast.periodPairs.map(([lag, pairs]) =>
          pairs === 0
            ? `lag ${lag} skipped · no training pairs, check gaps or use a shorter period or longer history`
            : `lag ${lag} · ${pairs} training pairs`
        ),
        forecast.calibrationEnabled ? `${forecast.calibrationPoints} calibration errors` : 'calibration off',
        forecast.holdoutMae != null && `holdout MAE ${forecast.holdoutMae.toFixed(2)}`,
        forecast.previousValueMae != null && `previous value MAE ${forecast.previousValueMae.toFixed(2)}`
      );
    }
    return [
      <div key={index}>
        <strong>{frame.name || refId}</strong> · {parts.filter(Boolean).join(' · ')}
      </div>,
    ];
  });
  if (!statuses?.length) {
    return null;
  }
  return (
    <div role="status">
      {statuses[0]}
      {statuses.length > 1 && (
        <details>
          <summary>{statuses.length - 1} more series</summary>
          {statuses.slice(1)}
        </details>
      )}
    </div>
  );
}

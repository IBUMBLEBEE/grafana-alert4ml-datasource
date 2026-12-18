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
  firstValidMs?: number | null;
  forecast?: {
    nLags?: number;
    lagReference?: string;
    intervalMode?: string;
    intervalSigma?: number;
    adaptivePath?: string;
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
    if (forecast) {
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
        ...forecast.periodPairs.map(([lag, pairs]) => `lag ${lag} · ${pairs} training pairs`),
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

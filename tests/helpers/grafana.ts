import type { DashboardPage } from '@grafana/plugin-e2e';
import { expect, Page, APIRequestContext } from '@playwright/test';
import fs from 'fs';
import path from 'path';
import { ALERT4ML_DATA_SOURCE_TYPE } from '../../src/types';

export const GRAFANA_URL = process.env.GRAFANA_URL || 'http://127.0.0.1:3000';
// The browser reaches Grafana through the published host port, while the
// backend plugin calls Grafana from inside the container/network namespace.
export const GRAFANA_INTERNAL_URL = process.env.GRAFANA_INTERNAL_URL || 'http://127.0.0.1:3000';
export const E2E_API_TOKEN_PATH = path.join(process.cwd(), 'playwright/.auth/grafana-api-token.txt');
export const ALERT4ML_DS_NAME = 'alert4ml-e2e';
export const TESTDATA_DS_NAME = 'testdata-e2e';
export const KMEANS_DETECT_LABEL = 'K-means';

export async function pluginMetrics(request: APIRequestContext) {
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

export function readE2EApiToken(): string {
  try {
    return fs.readFileSync(E2E_API_TOKEN_PATH, 'utf8').trim();
  } catch {
    return '';
  }
}

type CreateDataSourceFn = (args: {
  type: string;
  name?: string;
  jsonData?: Record<string, unknown>;
  secureJsonData?: Record<string, unknown>;
}) => Promise<{ name: string }>;

/** Create alert4ml datasource via Grafana API (used instead of provisioning). */
export async function createAlert4MLDataSource(createDataSource: CreateDataSourceFn) {
  const token = readE2EApiToken() || 'e2e-smoke-placeholder';
  return createDataSource({
    name: ALERT4ML_DS_NAME,
    type: ALERT4ML_DATA_SOURCE_TYPE,
    jsonData: {
      url: GRAFANA_INTERNAL_URL,
      trialMode: true,
    },
    secureJsonData: {
      apiToken: token,
    },
  });
}

export async function createTestDataSource(createDataSource: CreateDataSourceFn) {
  return createDataSource({
    name: TESTDATA_DS_NAME,
    type: 'grafana-testdata-datasource',
  });
}

/** Reload the registry after createDataSource replaces a UID, then use the
 * version-aware panel flow (including the Grafana 13 dashboard sidebar). */
export async function openAlert4MLPanel(page: Page, dashboard: DashboardPage) {
  await page.reload();
  const panel = await dashboard.addPanel();
  await panel.datasource.set(ALERT4ML_DS_NAME);
  await expect(page.getByText('Data Source Query')).toBeVisible();
  return panel;
}

export async function waitForDataSourceByName(request: APIRequestContext, name: string) {
  await expect
    .poll(
      async () => {
        const res = await request.get(`/api/datasources/name/${encodeURIComponent(name)}`);
        return res.ok();
      },
      { timeout: 15_000 }
    )
    .toBeTruthy();
}

function comboboxFilterText(optionText: string | RegExp): string {
  if (typeof optionText === 'string') {
    return optionText;
  }
  return optionText.source.replace(/^\/|\/[a-z]*$/gi, '');
}

/** Select a Grafana UI Combobox option by its InlineField label text. */
export async function selectComboboxByLabel(page: Page, label: string, optionText: string | RegExp) {
  const labelNode = page.getByText(label, { exact: true });
  const field = labelNode.locator('xpath=ancestor::div[contains(@class,"css-")][1]');
  const combobox = field.getByRole('combobox');
  if (typeof optionText === 'string' && (await combobox.inputValue()) === optionText) {
    return;
  }
  await combobox.click();
  const filter = comboboxFilterText(optionText);
  if (filter) {
    await combobox.pressSequentially(filter);
  }
  await page.getByRole('option', { name: optionText, exact: typeof optionText === 'string' }).click();
}

export async function expandHyperparameterSettings(page: Page) {
  await page.getByText('Hyperparameter Settings', { exact: true }).click();
}

export function skipWithoutApiToken() {
  const token = readE2EApiToken();
  if (!token) {
    return 'Grafana API token missing — ensure docker is up and e2e-setup project ran';
  }
  return false;
}

/** Assert plugin query response body has no known fatal error strings. */
export function expectQueryBodyHealthy(body: string) {
  expect(body).not.toMatch(/query [A-Z] failed:/);
  expect(body).not.toContain('request failed:');
  expect(body).not.toContain('"status":500');
  expect(body).not.toContain('frame has no rows');
  expect(body).not.toContain('historyFrame has no rows');
}

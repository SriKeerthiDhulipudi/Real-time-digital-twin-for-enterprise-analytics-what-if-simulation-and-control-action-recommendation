interface PrivacyAccounting {
  epsilon: number;
  delta: number;
  zcdp_rho: number;
  client_replacement_sensitivity: number;
  aggregate_noise_std: number;
}

interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  positive_rate: number;
}

interface FederatedTrainingSummary {
  rounds: number;
  participants: number;
  training_records: number;
  heldout_records: number;
  metrics: ModelMetrics;
  noise_multiplier: number;
  clip_norm: number;
  clipped_client_updates: number;
  secure_aggregation: string;
  privacy_accounting: PrivacyAccounting | null;
  privacy_note: string;
}

interface DatasetInfo {
  name: string;
  source: string;
  sample_rows?: number;
  positive_rows?: number;
  negative_rows?: number;
  negative_to_positive_sample_ratio?: number;
  sampling_note: string;
}

interface RiskBands {
  low: number;
  medium: number;
  high: number;
}

interface TwinState {
  client_count: number;
  feature_names: string[];
  dataset_info: DatasetInfo;
  baseline: {
    accounts: number;
    positive_rate: number;
    model_metrics: ModelMetrics;
    expected_loss: number;
    risk_bands: RiskBands;
  };
  federated_training: FederatedTrainingSummary;
  privacy_boundary: string;
}

interface ScenarioMetrics {
  risk_threshold: number;
  review_capacity_percent: number;
  intervention_strength_percent: number;
  review_count: number;
  review_rate: number;
  throughput_rate: number;
  expected_default_rate_before: number;
  expected_default_rate_after: number;
  expected_loss_before: number;
  expected_loss_after: number;
  expected_loss_reduction: number;
  heldout_flagged_defaults: number;
  heldout_flagged_count: number;
  assumption: string;
}

interface ScenarioResult {
  scenario: ScenarioMetrics;
  delta: {
    loss_reduction: number;
    throughput_change?: number;
  };
}

interface RecommendResult {
  priority: "balanced" | "risk_reduction" | "approval_throughput";
  metrics: ScenarioMetrics;
  recommendation: string;
  why: string;
}

interface TrainResponse {
  summary: TwinState;
}

interface DatasetResponse {
  summary: TwinState;
  reloaded?: boolean;
  uploaded?: boolean;
}

const numberFormat = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
});

function getEl<T extends HTMLElement = HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing DOM element #${id}`);
  return element as T;
}

const twinControls = {
  rounds: getEl<HTMLInputElement>("rounds"),
  noise: getEl<HTMLInputElement>("noise"),
  threshold: getEl<HTMLInputElement>("threshold"),
  capacity: getEl<HTMLInputElement>("capacity"),
  intervention: getEl<HTMLInputElement>("intervention"),
};

function formatPercent(value: number, digits = 1): string {
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

function setBusy(button: HTMLButtonElement, busy: boolean, label?: string): void {
  if (!button.dataset.originalLabel) button.dataset.originalLabel = button.innerHTML;
  button.disabled = busy;
  button.innerHTML = busy ? `<span class="spinner">↻</span> ${label ?? "Working"}` : button.dataset.originalLabel;
}

let toastTimer: number | undefined;
function toast(message: string, error = false): void {
  const element = getEl("toast");
  element.textContent = message;
  element.classList.toggle("error", error);
  element.classList.add("show");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => element.classList.remove("show"), 3600);
}

async function apiRequest<T>(path: string, body?: Record<string, unknown>): Promise<T> {
  const response = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const result = (await response.json()) as T & { error?: string };
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status})`);
  return result;
}

function renderTraining(training: FederatedTrainingSummary): void {
  const accounting = training.privacy_accounting;
  const privacySummary = accounting
    ? `Model-only ε≈${accounting.epsilon} (δ=${accounting.delta})`
    : "No model DP bound (zero noise)";
  getEl("training-meta").textContent =
    `${training.rounds} rounds · ${training.participants} simulated participants · ${training.training_records.toLocaleString()} local records · ${training.clipped_client_updates} updates clipped · ${privacySummary}`;
  const list = getEl("client-list");
  list.replaceChildren();
  for (let index = 0; index < training.participants; index += 1) {
    const client = document.createElement("div");
    client.className = "client";
    client.innerHTML = `<span class="client-icon">C${index + 1}</span><span class="client-name">CLIENT ${String(index + 1).padStart(2, "0")}</span><span class="client-state">LOCAL NODE</span>`;
    list.append(client);
  }
}

function renderState(state: TwinState): void {
  const baseline = state.baseline;
  const metrics = baseline.model_metrics;
  getEl("account-count").textContent = `${baseline.accounts.toLocaleString()} TRANSACTIONS`;
  getEl("dataset-source").textContent = state.dataset_info.name.toUpperCase();
  getEl("dataset-note").textContent = state.dataset_info.sampling_note;
  getEl("expected-loss").textContent = numberFormat.format(baseline.expected_loss);
  getEl("roc-auc").textContent = metrics.roc_auc.toFixed(3);
  getEl("recall").textContent = formatPercent(metrics.recall);
  getEl("positive-rate").textContent = formatPercent(baseline.positive_rate);
  getEl("privacy-note").textContent = state.privacy_boundary;
  getEl("risk-low").textContent = String(baseline.risk_bands.low);
  getEl("risk-medium").textContent = String(baseline.risk_bands.medium);
  getEl("risk-high").textContent = String(baseline.risk_bands.high);
  renderTraining(state.federated_training);
}

function updateControlLabels(): void {
  getEl<HTMLOutputElement>("rounds-value").value = twinControls.rounds.value;
  getEl("rounds-value").textContent = twinControls.rounds.value;
  const noiseFormatted = (Number(twinControls.noise.value) / 100).toFixed(2);
  getEl<HTMLOutputElement>("noise-value").value = noiseFormatted;
  getEl("noise-value").textContent = noiseFormatted;
  const thresholdFormatted = (Number(twinControls.threshold.value) / 100).toFixed(2);
  getEl<HTMLOutputElement>("threshold-value").value = thresholdFormatted;
  getEl("threshold-value").textContent = thresholdFormatted;
  getEl<HTMLOutputElement>("capacity-value").value = `${twinControls.capacity.value}%`;
  getEl("capacity-value").textContent = `${twinControls.capacity.value}%`;
  getEl<HTMLOutputElement>("intervention-value").value = `${twinControls.intervention.value}%`;
  getEl("intervention-value").textContent = `${twinControls.intervention.value}%`;
}

function renderScenario(result: ScenarioResult): void {
  const scenario = result.scenario;
  getEl("loss-reduction").textContent = formatPercent(scenario.expected_loss_reduction);
  getEl("loss-detail").textContent = `${numberFormat.format(Math.max(0, result.delta.loss_reduction))} exposure-weighted proxy units lower`;
  getEl("review-count").textContent = scenario.review_count.toLocaleString();
  getEl("review-rate").textContent = `${formatPercent(scenario.review_rate)} of held-out transactions · capacity ${scenario.review_capacity_percent}%`;
  getEl("throughput").textContent = formatPercent(scenario.throughput_rate);
  getEl("loss-after").textContent = numberFormat.format(scenario.expected_loss_after);
  getEl("result-status").textContent = `${scenario.review_count.toLocaleString()} transactions modeled for review`;
}

async function loadState(): Promise<void> {
  try {
    renderState(await apiRequest<TwinState>("/api/state"));
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    getEl("training-meta").textContent = message;
    toast(`Could not load model status: ${message}`, true);
  }
}

getEl<HTMLButtonElement>("simulate-button").addEventListener("click", async (event) => {
  const button = event.currentTarget as HTMLButtonElement;
  setBusy(button, true, "Simulating");
  getEl("recommendation-box").hidden = true;
  try {
    const result = await apiRequest<ScenarioResult>("/api/simulate", {
      risk_threshold: Number(twinControls.threshold.value) / 100,
      review_capacity: Number(twinControls.capacity.value) / 100,
      intervention_strength: Number(twinControls.intervention.value) / 100,
    });
    renderScenario(result);
    toast("Scenario complete. Baseline model and held-out data are unchanged.");
  } catch (error) {
    toast(error instanceof Error ? error.message : String(error), true);
  } finally {
    setBusy(button, false);
  }
});

getEl<HTMLButtonElement>("recommend-button").addEventListener("click", async (event) => {
  const button = event.currentTarget as HTMLButtonElement;
  setBusy(button, true, "Optimizing");
  try {
    const priority = getEl<HTMLSelectElement>("priority").value;
    const result = await apiRequest<RecommendResult>("/api/recommend", { priority });
    getEl("recommendation-title").textContent = result.recommendation;
    getEl("recommendation-why").textContent = result.why;
    getEl("recommendation-box").hidden = false;
    renderScenario({
      scenario: result.metrics,
      delta: { loss_reduction: result.metrics.expected_loss_before - result.metrics.expected_loss_after },
    });
    getEl("result-status").textContent = `Optimized for ${result.priority.replaceAll("_", " ")}`;
    toast("Policy recommendation generated from simulated scenarios.");
  } catch (error) {
    toast(error instanceof Error ? error.message : String(error), true);
  } finally {
    setBusy(button, false);
  }
});

getEl<HTMLButtonElement>("train-button").addEventListener("click", async (event) => {
  const button = event.currentTarget as HTMLButtonElement;
  setBusy(button, true, "Training clients");
  try {
    const result = await apiRequest<TrainResponse>("/api/train", {
      rounds: Number(twinControls.rounds.value),
      noise_multiplier: Number(twinControls.noise.value) / 100,
    });
    renderState(result.summary);
    getEl("recommendation-box").hidden = true;
    getEl("result-status").textContent = "Model retrained · run a new scenario";
    toast("Federated training complete. Evaluation uses the public sampled cohort's held-out records.");
  } catch (error) {
    toast(error instanceof Error ? error.message : String(error), true);
  } finally {
    setBusy(button, false);
  }
});

getEl<HTMLButtonElement>("upload-dataset-button").addEventListener("click", () => {
  getEl<HTMLInputElement>("dataset-file").click();
});

getEl<HTMLInputElement>("dataset-file").addEventListener("change", async (event) => {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  if (!file) return;
  const button = getEl<HTMLButtonElement>("upload-dataset-button");
  setBusy(button, true, "Updating dataset");
  try {
    const csv = await file.text();
    const result = await apiRequest<DatasetResponse>("/api/dataset/upload", { csv, name: file.name });
    renderState(result.summary);
    getEl("recommendation-box").hidden = true;
    getEl("result-status").textContent = "Live dataset updated · run a new scenario";
    toast(`Live dataset updated from ${file.name}.`);
  } catch (error) {
    toast(error instanceof Error ? error.message : String(error), true);
  } finally {
    input.value = "";
    setBusy(button, false);
  }
});

getEl<HTMLButtonElement>("reload-dataset-button").addEventListener("click", async (event) => {
  const button = event.currentTarget as HTMLButtonElement;
  setBusy(button, true, "Reloading");
  try {
    const result = await apiRequest<DatasetResponse>("/api/dataset/reload", {});
    renderState(result.summary);
    getEl("recommendation-box").hidden = true;
    getEl("result-status").textContent = "Dataset reloaded from disk · run a new scenario";
    toast("Dataset reloaded from disk.");
  } catch (error) {
    toast(error instanceof Error ? error.message : String(error), true);
  } finally {
    setBusy(button, false);
  }
});

Object.values(twinControls).forEach((control) => control.addEventListener("input", updateControlLabels));
updateControlLabels();
void loadState();

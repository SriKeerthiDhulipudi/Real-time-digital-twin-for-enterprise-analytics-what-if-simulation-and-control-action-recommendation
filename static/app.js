const number = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
});

const $ = (id) => document.getElementById(id);
const controls = {
  rounds: $("rounds"),
  noise: $("noise"),
  threshold: $("threshold"),
  capacity: $("capacity"),
  intervention: $("intervention"),
};

function formatPercent(value, digits = 1) {
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

function setBusy(button, busy, label) {
  if (!button.dataset.originalLabel) button.dataset.originalLabel = button.innerHTML;
  button.disabled = busy;
  button.innerHTML = busy ? `<span class="spinner">↻</span> ${label}` : button.dataset.originalLabel;
}

let toastTimer;
function toast(message, error = false) {
  const element = $("toast");
  element.textContent = message;
  element.classList.toggle("error", error);
  element.classList.add("show");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => element.classList.remove("show"), 3600);
}

async function request(path, body) {
  const response = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status})`);
  return result;
}

function renderTraining(training) {
  const accounting = training.privacy_accounting;
  const privacySummary = accounting
    ? `Model-only ε≈${accounting.epsilon} (δ=${accounting.delta})`
    : "No model DP bound (zero noise)";
  $("training-meta").textContent =
    `${training.rounds} rounds · ${training.participants} simulated participants · ${training.training_records.toLocaleString()} local records · ${training.clipped_client_updates} updates clipped · ${privacySummary}`;
  const list = $("client-list");
  list.replaceChildren();
  for (let index = 0; index < training.participants; index += 1) {
    const client = document.createElement("div");
    client.className = "client";
    client.innerHTML = `<span class="client-icon">C${index + 1}</span><span class="client-name">CLIENT ${String(index + 1).padStart(2, "0")}</span><span class="client-state">LOCAL NODE</span>`;
    list.append(client);
  }
}

function renderState(state) {
  const baseline = state.baseline;
  const metrics = baseline.model_metrics;
  $("account-count").textContent = `${baseline.accounts.toLocaleString()} TRANSACTIONS`;
  $("dataset-source").textContent = state.dataset_info.name.toUpperCase();
  $("dataset-note").textContent = state.dataset_info.sampling_note;
  $("expected-loss").textContent = number.format(baseline.expected_loss);
  $("roc-auc").textContent = metrics.roc_auc.toFixed(3);
  $("recall").textContent = formatPercent(metrics.recall);
  $("positive-rate").textContent = formatPercent(baseline.positive_rate);
  $("privacy-note").textContent = state.privacy_boundary;
  $("risk-low").textContent = baseline.risk_bands.low;
  $("risk-medium").textContent = baseline.risk_bands.medium;
  $("risk-high").textContent = baseline.risk_bands.high;
  renderTraining(state.federated_training);
}

function updateControlLabels() {
  $("rounds-value").value = controls.rounds.value;
  $("rounds-value").textContent = controls.rounds.value;
  $("noise-value").value = (Number(controls.noise.value) / 100).toFixed(2);
  $("noise-value").textContent = (Number(controls.noise.value) / 100).toFixed(2);
  $("threshold-value").value = (Number(controls.threshold.value) / 100).toFixed(2);
  $("threshold-value").textContent = (Number(controls.threshold.value) / 100).toFixed(2);
  $("capacity-value").value = `${controls.capacity.value}%`;
  $("capacity-value").textContent = `${controls.capacity.value}%`;
  $("intervention-value").value = `${controls.intervention.value}%`;
  $("intervention-value").textContent = `${controls.intervention.value}%`;
}

function renderScenario(result) {
  const scenario = result.scenario;
  $("loss-reduction").textContent = formatPercent(scenario.expected_loss_reduction);
  $("loss-detail").textContent = `${number.format(Math.max(0, result.delta.loss_reduction))} exposure-weighted proxy units lower`;
  $("review-count").textContent = scenario.review_count.toLocaleString();
  $("review-rate").textContent = `${formatPercent(scenario.review_rate)} of held-out transactions · capacity ${scenario.review_capacity_percent}%`;
  $("throughput").textContent = formatPercent(scenario.throughput_rate);
  $("loss-after").textContent = number.format(scenario.expected_loss_after);
  $("result-status").textContent = `${scenario.review_count.toLocaleString()} transactions modeled for review`;
}

async function loadState() {
  try {
    renderState(await request("/api/state"));
  } catch (error) {
    $("training-meta").textContent = error.message;
    toast(`Could not load model status: ${error.message}`, true);
  }
}

$("simulate-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  setBusy(button, true, "Simulating");
  $("recommendation-box").hidden = true;
  try {
    const result = await request("/api/simulate", {
      risk_threshold: Number(controls.threshold.value) / 100,
      review_capacity: Number(controls.capacity.value) / 100,
      intervention_strength: Number(controls.intervention.value) / 100,
    });
    renderScenario(result);
    toast("Scenario complete. Baseline model and held-out data are unchanged.");
  } catch (error) {
    toast(error.message, true);
  } finally {
    setBusy(button, false);
  }
});

$("recommend-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  setBusy(button, true, "Optimizing");
  try {
    const result = await request("/api/recommend", { priority: $("priority").value });
    $("recommendation-title").textContent = result.recommendation;
    $("recommendation-why").textContent = result.why;
    $("recommendation-box").hidden = false;
    renderScenario({
      scenario: result.metrics,
      delta: { loss_reduction: result.metrics.expected_loss_before - result.metrics.expected_loss_after },
    });
    $("result-status").textContent = `Optimized for ${result.priority.replaceAll("_", " ")}`;
    toast("Policy recommendation generated from simulated scenarios.");
  } catch (error) {
    toast(error.message, true);
  } finally {
    setBusy(button, false);
  }
});

$("train-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  setBusy(button, true, "Training clients");
  try {
    const result = await request("/api/train", {
      rounds: Number(controls.rounds.value),
      noise_multiplier: Number(controls.noise.value) / 100,
    });
    renderState(result.summary);
    $("recommendation-box").hidden = true;
    $("result-status").textContent = "Model retrained · run a new scenario";
    toast("Federated training complete. Evaluation uses the public sampled cohort's held-out records.");
  } catch (error) {
    toast(error.message, true);
  } finally {
    setBusy(button, false);
  }
});

$("upload-dataset-button").addEventListener("click", () => {
  $("dataset-file").click();
});

$("dataset-file").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const button = $("upload-dataset-button");
  setBusy(button, true, "Updating dataset");
  try {
    const csv = await file.text();
    const result = await request("/api/dataset/upload", { csv, name: file.name });
    renderState(result.summary);
    $("recommendation-box").hidden = true;
    $("result-status").textContent = "Live dataset updated · run a new scenario";
    toast(`Live dataset updated from ${file.name}.`);
  } catch (error) {
    toast(error.message, true);
  } finally {
    event.target.value = "";
    setBusy(button, false);
  }
});

$("reload-dataset-button").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  setBusy(button, true, "Reloading");
  try {
    const result = await request("/api/dataset/reload", {});
    renderState(result.summary);
    $("recommendation-box").hidden = true;
    $("result-status").textContent = "Dataset reloaded from disk · run a new scenario";
    toast("Dataset reloaded from disk.");
  } catch (error) {
    toast(error.message, true);
  } finally {
    setBusy(button, false);
  }
});

Object.values(controls).forEach((control) => control.addEventListener("input", updateControlLabels));
updateControlLabels();
loadState();

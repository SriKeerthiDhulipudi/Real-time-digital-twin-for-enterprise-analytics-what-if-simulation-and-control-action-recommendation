# F09 Enterprise Decision Twin

[![Live on Vercel](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel)](https://f09-enterprise-decision-twin.vercel.app)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![JavaScript](https://img.shields.io/badge/JavaScript-ES2022-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![HTML5](https://img.shields.io/badge/HTML5-Dashboard-E34F26?style=for-the-badge&logo=html5&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/HTML)
[![CSS3](https://img.shields.io/badge/CSS3-Styling-1572B6?style=for-the-badge&logo=css3&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/CSS)
[![Docker](https://img.shields.io/badge/Docker-Container-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

**Live App:** <https://f09-enterprise-decision-twin.vercel.app>

An interactive **Enterprise Decision Twin** prototype combining **simulated federated logistic regression**, **what-if fraud-review policy simulation**, and **automated control-action recommendation** on a deterministic public credit-card fraud research cohort.

> Standalone project inspired by *Real-Time Digital Twin for Enterprise Analytics: What-If Simulation and Control Action Recommendation*. Intentionally separate from the Ethereum Sepolia digital-twin project and from the F08 federated-analytics MVP.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Languages & Tech Stack](#languages--tech-stack)
- [System Architecture](#system-architecture)
- [How It Works](#how-it-works)
- [Public Cohort Dataset](#public-cohort-dataset)
- [API Reference](#api-reference)
- [Run Locally](#run-locally)
- [Running Tests](#running-tests)
- [Vercel Deployment](#vercel-deployment)
- [Project Structure](#project-structure)
- [Research Integrity & Privacy Boundary](#research-integrity--privacy-boundary)

---

## Key Capabilities

- **Federated Model Operations (Simulated In-Process):** Trains a shared logistic regression model across **5 chronological client partitions** using clipped local updates (`clip_norm = 0.1`), pairwise additive masking (`pairwise_masked_sum`), and configurable Gaussian noise (`noise_multiplier` in `[0.0, 1.0]`).
- **Model-Update Privacy Accounting:** Computes a conditional client-level **zero-Concentrated Differential Privacy (zCDP)** bound $(\varepsilon, \delta = 10^{-6})$ when `noise_multiplier > 0`.
- **Isolated What-If Policy Lab:** Evaluates **risk threshold** (`0.10–0.90`), **manual review capacity** (`0%–50%`), and **assumed intervention strength** (`0%–60%`) on a copy of held-out predictions without altering client data or baseline model state.
- **Control Action Optimizer:** Searches **120 policy combinations** (`6 thresholds × 5 capacities × 4 interventions`) across three priorities—`balanced`, `risk_reduction`, and `approval_throughput`—and explains the recommended policy.
- **Live Cohort Reload & CSV Upload:** Supports reloading the bundled sample dataset from disk or uploading a custom cohort CSV at runtime via the dashboard UI or API.

---

## Languages & Tech Stack

| Language / Tool | Role in Project | Files |
| :--- | :--- | :--- |
| **Python 3.10+** | Core federated ML, zCDP privacy accounting, what-if simulator, 120-grid optimizer, HTTP server, and automated tests | `enterprise_twin.py`, `server.py`, `api/index.py`, `prepare_creditcard_sample.py`, `tests/` |
| **TypeScript** | Strictly typed frontend domain models (`TwinState`, `ScenarioResult`, `RecommendResult`) and UI controller | `static/app.ts`, `tsconfig.json` |
| **JavaScript (ES2022)** | Browser-ready interactive frontend state, API requests (`fetch`), live slider controls, and KPI rendering | `static/app.js` |
| **HTML5** | Semantic dashboard UI structure and accessibility landmarks | `static/index.html` |
| **CSS3** | Responsive dark-themed layout, cards, range sliders, and grid styling | `static/styles.css` |
| **Dockerfile** | Portable Python 3.12 container image for running the Decision Twin anywhere or publishing to GHCR | `Dockerfile` |
| **Shell (Bash)** | Local bootstrap script for dependency install, test execution, and server startup | `scripts/run_local.sh` |
| **YAML / JSON** | GitHub Actions CI/CD workflows and Vercel serverless configuration | `.github/workflows/`, `vercel.json` |
| **NumPy** | Vectorized logistic regression, clipping, masking, and risk-metric calculations | `requirements.txt` |

---

## System Architecture

```mermaid
flowchart LR
    UI["Dashboard UI (static/index.html, app.js, styles.css)"]
    HTTP["HTTP Handler (server.py / api/index.py)"]
    TWIN["EnterpriseTwin Engine (enterprise_twin.py)"]
    DATA["Sampled Public Cohort (creditcard-twin-sample.csv)"]
    FL["Federated Training (5 Clients, Clip + Mask + Optional Noise)"]
    SIM["What-If Sandbox & 120-Grid Optimizer (Held-Out Copy)"]

    UI <-->|"REST JSON / Static Assets"| HTTP
    HTTP <-->|"Thread-Safe State (RLock)"| TWIN
    DATA -->|"Chronological 80/20 Split"| TWIN
    TWIN --> FL
    FL -->|"Predicted Risk Scores"| SIM
```

The same `EnterpriseTwinHandler` powers both local development (`server.py` via `ThreadingHTTPServer` on port `8009`) and serverless production (`api/index.py` on Vercel).

---

## How It Works

### 1. Temporal Partitioning & Feature Scaling
- `load_creditcard_clients` validates the CSV schema (`client_id`, `Time`, `Amount`, `Class`, `V1`–`V28`) across **5 partitions**, verifies that each partition is chronologically ordered by `Time`, and splits each partition into **80% training / 20% chronological holdout**.
- PCA components `V1`–`V28` are clipped to `[-10, 10]` and scaled by `1/10`, paired with `log1p(Amount) / 10` (`log_amount`) and `Time / 172800` (`relative_time`). `Amount` is used as an exposure proxy.

### 2. Federated Training & Conditional zCDP Accounting
- For `1` to `30` rounds, each client runs 3 local gradient-descent epochs (`learning_rate = 0.35`, L2 regularization `0.015`) from the global weights.
- Each client update is L2-clipped to `0.1`, weighted by training sample count, summed via `pairwise_masked_sum`, and averaged.
- When `noise_multiplier > 0`, Gaussian noise with standard deviation `noise_multiplier * (2 * clip_norm * max_client_weight)` is added to the mean update, and `client_level_privacy_bound` converts the zCDP parameter $\rho$ into $(\varepsilon, \delta = 10^{-6})$.
- Evaluation metrics (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `positive_rate`) are computed on the combined chronological holdout using a `0.30` classification threshold.

### 3. Isolated Policy Simulation & Optimization
- `scenario_metrics` selects held-out transactions with score $\ge$ `risk_threshold`, caps the review queue at `floor(N * review_capacity)` highest-risk transactions, and scales reviewed transaction risk by `1 - intervention_strength`.
- `recommend_action` evaluates **120 combinations** (`threshold ∈ {0.25, 0.35, 0.45, 0.55, 0.65, 0.75}`, `capacity ∈ {0.05, 0.10, 0.15, 0.20, 0.30}`, `intervention ∈ {0.15, 0.30, 0.45, 0.60}`) against a priority-weighted utility objective combining risk-proxy reduction, approval throughput, and review-rate cost.

---

## Public Cohort Dataset

- **Source:** [OpenML Dataset 1597](https://www.openml.org/d/1597) (credit-card fraud benchmark). The local raw ARFF source (`data/public/creditcard.arff`, `150,829,308` bytes, MD5 `178bcf9bb1f31a3dfe12d0e577884add`) is excluded from git and Vercel uploads.
- **Prepared Cohort (`data/public/creditcard-twin-sample.csv`):** **10,332 rows** containing all **492** fraud cases plus **9,840** deterministically sampled non-fraud transactions (`20:1` case-control sampling), split into 5 chronological client partitions.
- **Rebuild the derived CSV** from the raw ARFF file:

```powershell
python prepare_creditcard_sample.py data\public\creditcard.arff data\public\creditcard-twin-sample.csv
```

---

## API Reference

| Method | Endpoint | Description | Request Body / Parameters |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Serves the Enterprise Decision Twin dashboard (`static/index.html`) | — |
| `GET` | `/static/app.js`, `/static/styles.css` | Serves frontend scripts and styles | — |
| `GET` | `/api/state`, `/api/health` | Returns baseline cohort metrics, federated training details, and privacy note | — |
| `POST` | `/api/simulate` | Runs an isolated what-if scenario on held-out predictions | `{"risk_threshold": 0.3, "review_capacity": 0.1, "intervention_strength": 0.2}` |
| `POST` | `/api/recommend` | Searches 120 combinations and returns optimal policy | `{"priority": "balanced" \| "risk_reduction" \| "approval_throughput"}` |
| `POST` | `/api/train` | Retrains the federated model across all 5 simulated clients | `{"rounds": 1..30, "noise_multiplier": 0.0..1.0}` |
| `POST` | `/api/dataset/reload` | Reloads `data/public/creditcard-twin-sample.csv` from disk | `{}` |
| `POST` | `/api/dataset/upload` | Loads an uploaded CSV cohort into memory (max 20 MB) | `{"csv": "...", "name": "Optional Name"}` |

---

## Run Locally

Requires **Python 3.10+** and **NumPy** (`numpy>=1.26,<3`).

```powershell
git clone https://github.com/SriKeerthiDhulipudi/Real-time-digital-twin-for-enterprise-analytics-what-if-simulation-and-control-action-recommendation.git
cd Real-time-digital-twin-for-enterprise-analytics-what-if-simulation-and-control-action-recommendation
python -m pip install -r requirements.txt
python server.py
```

Open <http://127.0.0.1:8009> in your browser. Press `Ctrl+C` to stop the server.

---

## Running Tests

The test suite covers federated training, zCDP privacy accounting, scenario isolation, policy recommendation, input validation, and live dataset reloading/uploading:

```powershell
pytest
```

Or using Python's built-in test runner:

```powershell
python -m unittest discover -s tests -v
```

---

## Vercel Deployment

The repository is configured for zero-config Python serverless deployment on Vercel:

- **[api/index.py](api/index.py):** Subclasses `EnterpriseTwinHandler` and restores the original path across Vercel's internal rewrite (`_restore_rewritten_path`).
- **[vercel.json](vercel.json):** Bundles `data/public/creditcard-twin-sample.csv` and `static/**` via `includeFiles` and routes all requests to `/api/index.py`.
- **[.vercelignore](.vercelignore):** Excludes the 150 MB raw `data/public/creditcard.arff` file, tests, and caches from serverless uploads.

To deploy directly via Vercel CLI:

```powershell
vercel login
vercel --prod --yes
```

---

## Project Structure

```text
F09-Enterprise-Decision-Twin/
├── .github/
│   └── workflows/
│       ├── ci.yml                   # Automated pytest CI on push & PR
│       └── release-and-package.yml  # Auto GitHub Release & GHCR Docker package on v* tags
├── api/
│   └── index.py                     # Vercel Python serverless entrypoint
├── data/
│   └── public/
│       └── creditcard-twin-sample.csv  # Deterministic 10,332-row cohort sample
├── scripts/
│   └── run_local.sh                 # Shell bootstrap script for local setup & tests
├── static/
│   ├── index.html                   # Decision Twin dashboard UI
│   ├── app.ts                       # Strictly typed TypeScript frontend source
│   ├── app.js                       # Browser-ready JavaScript bundle
│   └── styles.css                   # Responsive dark-themed UI styles
├── tests/
│   ├── conftest.py
│   ├── test_enterprise_twin.py      # Federated training, DP, simulation & optimizer tests
│   └── test_server_live_dataset.py  # Live dataset reload & CSV upload API tests
├── Dockerfile                       # Container image definition (Python 3.12-slim)
├── tsconfig.json                    # TypeScript compiler configuration
├── enterprise_twin.py               # Core ML, federated aggregation, zCDP & optimizer logic
├── prepare_creditcard_sample.py     # Deterministic ARFF-to-CSV cohort builder
├── server.py                        # Local HTTP server & shared EnterpriseTwinHandler
├── requirements.txt                 # Python dependencies (numpy)
├── vercel.json                      # Vercel serverless routing & includeFiles config
├── .vercelignore                    # Excludes raw ARFF & dev files from Vercel uploads
└── README.md
```

---

## Research Integrity & Privacy Boundary

- **Non-Calibrated Case-Control Sample:** Because the cohort uses 20:1 case-control sampling (`4.76%` positive rate), predicted probabilities, exposure-weighted risk proxies, and loss reductions are exploratory and **not calibrated to population or production risk**. PCA variables (`V1`–`V28`) do not retain original transaction feature meanings.
- **Simulated In-Process Federation:** All 5 client partitions run in a single process. `pairwise_masked_sum` illustrates the mathematical shape of additive masking, **not cryptographic secure aggregation**, and provides no distributed confidentiality.
- **Conditional Privacy Bound:** The reported zCDP $\varepsilon$ is a **model-update-only** client-level bound assuming replace-one adjacency, fixed public client weights, full participation, clipped updates, and a trusted aggregator. Held-out metrics, recommendations, and metadata are not privatized.
- **Scenario Assumptions Only:** `intervention_strength` is a user-supplied proportional risk reduction applied in simulation, not a causal estimate. Do not use this prototype for operational lending, fraud enforcement, or credit decisions.

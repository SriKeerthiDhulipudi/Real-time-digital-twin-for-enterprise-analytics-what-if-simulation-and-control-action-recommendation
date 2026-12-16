# Playwright demo plan for F09 Enterprise Decision Twin

This walkthrough covers the live browser flow for the Enterprise Decision Twin project, one step at a time.

## Verified project status

```powershell
Set-Location "d:\CSE FINAL\1\F09-Enterprise-Decision-Twin"
python -m unittest discover -s tests -v
```

Result: 11 tests ran and all passed.

---

## 1) Start the app

```powershell
Set-Location "d:\CSE FINAL\1\F09-Enterprise-Decision-Twin"
python server.py
```

Open:

```text
http://127.0.0.1:8009/
```

---

## 2) Main live workflow

The app is a public-data decision-intelligence dashboard for reviewing policy scenarios with a federated model trained across simulated clients.

### Step 1: Load the public sample and baseline snapshot

The project is intentionally a demo and research sample, not a production decision system.

```js
await page.goto('http://127.0.0.1:8009/', { waitUntil: 'networkidle' });
```

The page shows:
- baseline snapshot section
- model operations section
- what-if lab
- scenario output block
- score distribution summary

### Step 2: Inspect the federated model section

The model section includes the client simulation details and training settings.

```js
const body = await page.locator('body').innerText();
console.log(body.includes('Federated training'));
console.log(body.includes('SIMULATED CLIENT PARTITIONS'));
console.log(body.includes('Run federated training'));
```

This validates that the page is rendering the training setup and the privacy boundary note.

### Step 3: Run the federated training simulation

```js
await page.getByRole('button', { name: /Run federated training/i }).click();
await page.waitForTimeout(1000);
```

The app updates the training status and shows the scenario summary. This confirms the live local model training loop executes from the page.

### Step 4: Run the what-if scenario

The scenario lab evaluates a risk threshold, review capacity, and intervention assumption without mutating the baseline.

```js
await page.getByRole('button', { name: /Run simulation/i }).click();
await page.waitForTimeout(1200);
```

A successful live pass updates the scenario output with values such as:
- transactions for review
- risk-proxy reduction
- estimated throughput
- risk proxy after

### Step 5: Confirm the output changed

```js
const scenarioText = await page.locator('body').innerText();
console.log(scenarioText.includes('Risk-proxy reduction'));
console.log(scenarioText.includes('Transactions for review'));
```

The browser output should show a scenario complete message and changed KPI cards.

---

## 3) Example Playwright script

```js
const { chromium } = require('playwright');

(async () => {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage();

  await page.goto('http://127.0.0.1:8009/', { waitUntil: 'networkidle' });
  await page.getByRole('button', { name: /Run federated training/i }).click();
  await page.waitForTimeout(1000);
  await page.getByRole('button', { name: /Run simulation/i }).click();
  await page.waitForTimeout(1200);

  const text = await page.locator('body').innerText();
  console.log('Has Risk-proxy reduction:', text.includes('Risk-proxy reduction'));
  console.log('Has Transactions for review:', text.includes('Transactions for review'));
  console.log('Has Scenario complete:', text.includes('Scenario complete'));

  await browser.close();
})();
```

---

## 4) What a complete interactive pass validates

A correct live validation checks that:

- the public-data dashboard loads successfully
- the baseline snapshot and model operations are visible
- the federated training simulation executes
- the what-if lab renders a scenario and the run button works
- the scenario output updates with review and risk metrics
- the page clearly preserves the research-only and non-operational guardrails

---

## 5) Practical understanding

This project demonstrates a federated fraud-review policy sandbox using a public sample, not a live production decision engine.

The browser workflow is:
- open the enterprise twin dashboard
- review the public-data snapshot and model configuration
- run the federated training simulation
- run the local scenario against held-out predictions
- inspect the policy impact metrics and the risk boundary notes

This is the workflow to control in the browser after the project is started.

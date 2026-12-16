# F09 Enterprise Decision Twin MVP

**Live Demo:** <https://f09-enterprise-decision-twin.vercel.app>

Standalone project inspired by **Real-Time Digital Twin for Enterprise Analytics: What-If Simulation and Control Action Recommendation**. This is intentionally separate from the Ethereum Sepolia digital-twin project and from the F08 federated-analytics MVP.

## Run locally

Requires Python 3.10+ and NumPy.

```powershell
cd "D:\CSE FINAL\1\F09-Enterprise-Decision-Twin"
python -m pip install -r requirements.txt
python server.py
```

Open <http://127.0.0.1:8009>. The initial model is trained from the bundled OpenML credit-card fraud sample. Stop with **Ctrl+C**.

## Public data

- Source: [OpenML dataset 1597](https://www.openml.org/d/1597), derived from the public credit-card fraud benchmark. The bundled ARFF source is 150,829,308 bytes (under the 500 MB per-project limit); its OpenML MD5 is `178bcf9bb1f31a3dfe12d0e577884add`.
- The deterministic prepared cohort contains 10,332 rows: all 492 fraud examples and 9,840 randomly sampled non-fraud examples (20:1 case-control sampling). It is split into five chronological, simulated client partitions; each partition's final 20% is held out.
- `Time`, `Amount`, and `V1`–`V28` are used as model inputs; `Class` is the label and is excluded from training features. `Amount` is used as an exposure proxy, not a calibrated financial loss.
- The sample prevalence (4.76%) is not the source population prevalence. Model probabilities, expected-loss values, and policy comparisons are exploratory and are not calibrated to population or production risk.
- Rebuild the derived CSV from the bundled ARFF file with:

```powershell
python prepare_creditcard_sample.py data\public\creditcard.arff data\public\creditcard-twin-sample.csv
```

## Implemented functionality

- Five simulated client partitions from a public, case-control-sampled fraud cohort and a federated logistic-regression training loop.
- Client updates are clipped to an L2 norm of 0.1, pairwise-masked before summation, and averaged in one local process.
- Optional Gaussian noise is applied to each aggregate model update. For nonzero noise, the application reports a client-level replace-one zCDP bound for the model update only (fixed public aggregation weights, full client participation, and a trusted aggregator).
- A per-client chronological holdout reports accuracy, precision, recall, F1, ROC-AUC, exposure-weighted risk proxy, and sampled-cohort positive prevalence. The data loader verifies each partition is time-ordered before making the final-20% holdout. Classification metrics use a disclosed 0.30 score threshold.
- A digital-twin policy sandbox tests risk threshold, manual-review capacity, and an assumed intervention strength without changing the trained model or baseline predictions.
- Scenario metrics include expected loss before/after, loss reduction, review queue, throughput, and held-out flagged outcomes.
- An optimizer searches 120 policy combinations for balanced, risk-reduction, or approval-throughput priorities and explains the chosen scenario.
- Local dashboard shows federated training rounds, participants, data source, KPI summaries, recommendation trace, and privacy/simulation boundaries.

## Research integrity and privacy boundary

The dataset's PCA-transformed variables do not have the original transaction feature meanings. The case-control sample changes class prevalence, so positive-rate, probability, loss, and scenario results are not population-calibrated and must not be used for operational decisions. Client partitions are simulated and execute in a single local process; this is not distributed federated infrastructure. No production data upload or model artifact persistence is implemented. Update clipping, masking, noise, and accounting are educational demonstrations; the accounting bound is conditional and is not a certified full-system privacy guarantee.

Pairwise additive masks cancel during aggregation to demonstrate the secure-aggregation shape of the protocol. This implementation is **not cryptographic secure aggregation**: updates, masks, and clients share one process, there is no dropout/threshold protocol, and it offers no real confidentiality. The reported zCDP epsilon is a model-update-only client-level bound under replace-one adjacency, fixed public client weights, full participation, clipped updates, and trusted post-aggregation noise. Evaluation metrics, recommendations, client metadata, and side channels are not privatized, so this is not a full-system DP guarantee. Zero noise disables the bound.

The "intervention strength" is a user-supplied scenario assumption applied proportionally to risk for reviewed accounts; it is not a learned causal effect. Action recommendations are simulation outputs only and are not executed. Do not use this prototype for lending, fraud enforcement, credit decisions, or other high-impact decisions.

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Files

- `enterprise_twin.py` — synthetic test data and public cohort loading, federated training, holdout evaluation, what-if KPI calculation, and action optimizer.
- `prepare_creditcard_sample.py` — bounded deterministic ARFF-to-CSV case-control sample preparation.
- `server.py` — localhost-only API.
- `static/` — enterprise digital-twin dashboard and simulation controls.
- `tests/` — federated training, privacy-setting, scenario isolation, policy optimization, and validation tests.

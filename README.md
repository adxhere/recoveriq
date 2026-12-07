# RecoverIQ

**Agentic payment failure recovery.** Most retry systems fire on a fixed schedule — attempt again at 1h, 24h, 72h — regardless of *why* the payment failed. That is the wrong unit of decision. A card that expired will never succeed on a retry, no matter how many you send. A payment that failed on a bank outage will succeed almost certainly, but only after the outage clears. A customer who abandoned an OTP screen is worth chasing within minutes and worthless within hours.

RecoverIQ classifies each failure by root cause, then decides **when** to retry, **which rail** to retry on, and **whether to nudge the customer** — per failure, not per schedule.

## Why the failure cause is the whole game

Running the recovery oracle across generated traffic, the optimal action for each cause:

| Failure cause | Best delay | Best rail | Ceiling |
|---|---|---|---|
| `INSUFFICIENT_FUNDS` | 4.8 days | same | 0.46 |
| `BANK_DOWNTIME` | 1.3 hours | switch | 0.98 |
| `UPI_COLLECT_EXPIRED` | immediate | same | 0.69 |
| `OTP_DROPOFF` | immediate | switch to low-friction | 0.84 |
| `CARD_EXPIRED` | immediate | **must** switch | 0.56 |
| `GATEWAY_TIMEOUT` | ~5 hours | either | 0.97 |
| `LIMIT_EXCEEDED` | 10 hours (midnight reset) | switch | 0.97 |

Seven causes, seven different correct answers, spanning *immediate* to *five days* and *same rail* to *must switch*. No fixed schedule can serve all of them. That gap is the recoverable revenue.

## Architecture

```
transactions.csv ──► classifier ──► policy agent ──► retry plan
                     (why?)         (when/where/     │
                                     whether)        │
                                                     ▼
                        eval harness ◄──────── recovery oracle
                        (uplift vs baseline)   (counterfactual truth)
```

**1. Failure classifier** — maps raw gateway responses to one of ten root causes. Three tiers: unambiguous provider codes resolve by lookup, free text disambiguates overloaded codes, and transaction context breaks the remaining ties. Every prediction carries a confidence and a reason.

**92.1% accuracy against a 77.5% code-only baseline** — 64.7% of the baseline's errors removed. The problem is real: `UNKNOWN` is the single most common response code in generated traffic, and ISO-8583 `05` hides four different causes behind one number.

The strongest signal turns out not to be in the response at all. Distinguishing a bank outage from an isolated decline works best by asking whether *other customers on the same bank are failing right now* — a fleet-level feature computable from the ledger alone.

| Tier | Share of failures | Accuracy |
|---|---|---|
| Code lookup | 59.4% | 100% |
| Text signals | 31.9% | 91.3% |
| Context priors | 8.8% | 41.2% |

The context tier is weak, and that is reported rather than hidden: it handles only the cases where the provider told us nothing useful. Those 8.8% are the ones the LLM policy layer will be asked to reason about.

**2. Retry policy agent** — reads the recovery profile for the predicted cause and produces a plan: retry time, rail, and whether to message the customer. Every attempt must clear its own gateway fee in expected value, so declining to retry is a valid output.

### Results

Scored against the industry-standard fixed schedule, on identical latent conditions:

| Strategy | Recovery | Value | Attempts | Wasted | Net value | % of oracle |
|---|---|---|---|---|---|---|
| No retry | 0% | 0% | 0 | — | ₹0 | 0% |
| Fixed 1h/24h/72h | 48.3% | 45.9% | 2,753 | 25.5% | ₹1,148,968 | 57.3% |
| Aggressive | 50.7% | 51.5% | 2,839 | 17.6% | ₹1,287,830 | 64.2% |
| **RecoverIQ** | **82.0%** | **77.4%** | **1,673** | **0.1%** | **₹1,942,673** | **96.6%** |

**+69.7% relative recovery on 39% fewer attempts.** Value per attempt goes from ₹420 to ₹1,164, and wasted attempts — retries with under a 2% chance of succeeding — fall from a quarter of all spend to essentially zero.

The aggressive baseline is the instructive one. It spends *more* than the fixed schedule and recovers barely more, because timing and routing are what matter, not volume.

### Robustness

The agent and the oracle both read the same recovery profiles, which means the agent knows the true shape of the world it plans in. A deployed system would have to learn those parameters and would get them wrong. So the agent's beliefs can be deliberately corrupted:

| Parameter error | Recovery | Value | % of oracle |
|---|---|---|---|
| 0% | 82.0% | 77.4% | 96.6% |
| ±20% | 81.7% | 76.4% | 95.3% |
| ±40% | 80.2% | 75.1% | 93.8% |
| ±60% | 79.1% | 72.6% | 90.6% |

At 60% parameter error the agent still recovers 79.1%, against the fixed schedule's 48.3%. **The gains come from structure, not calibration** — from knowing that an expired card needs a different rail and a balance decline needs a different week, rather than from knowing either parameter precisely. That is the result that would survive contact with real traffic.

**3. Route switcher** — picks the fallback rail by conversion quality and friction, not availability alone.

**4. Dunning agent** — generates a recovery message matched to cause and customer value. Stays silent when the customer cannot act on the failure.

**5. Evaluation harness** — the part that matters.

## Honest evaluation

The hard problem in recovery is that real data only tells you what happened for the retry you actually made. You cannot observe whether a *different* retry would have worked, so you cannot compare strategies.

RecoverIQ assigns every failed transaction a hidden latent state at generation time — outage duration, funding delay, customer responsiveness, purchase intent, whether the instrument is dead. The oracle resolves any `(time, rail, nudge)` retry against that state, deterministically. Two strategies are therefore scored against the same underlying world, and reruns produce identical numbers.

This gives three metrics per strategy:

- **Recovery rate** against a fixed-schedule baseline
- **Wasted attempts** — retries with a near-zero chance of succeeding, which cost gateway fees and irritate issuers
- **% of oracle captured** — how much of the theoretically available recovery the strategy actually got

The last one is the useful one. Raw recovery rate flatters any strategy that gets lucky with easy failures.

## Data generation

Synthetic traffic is calibrated to Indian payment characteristics rather than sampled uniformly:

- **Rail mix** — UPI 58%, card 21%, netbanking 9%, wallet 8%, e-mandate 4%
- **Observed failure rate** — 14.3% overall (UPI 13.5%, e-mandate 22.1%), in line with published Indian benchmarks
- **Salary-cycle seasonality** — insufficient-funds declines rise through the back half of the month and drop after payday
- **Correlated outages** — bank downtime arrives in bank-specific bursts, so those failures cluster rather than scatter
- **Diurnal volume** — evening peak, overnight trough
- **Long-tail values** — log-normal by merchant category and customer segment

Ground truth lives in a separate `latent.csv` that the classifier and policy agent never read. Keeping the boundary at the file level makes it hard to leak by accident.

## Quickstart

```bash
git clone https://github.com/<your-username>/recoveriq.git
cd recoveriq

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Generate traffic
python -m recoveriq.generate -n 50000 -d 60

# Verify the oracle behaves
pytest -q

# Score the classifier against the code-only baseline
python scripts/eval_classifier.py

# Compare recovery strategies (--limit keeps it quick)
python scripts/eval_recovery.py --limit 1500

# Test robustness to a mistaken world model
python scripts/eval_recovery.py --limit 1200 --sweep

# Build the results report (reports/index.html)
python scripts/build_report.py --limit 1200

# Run the console
uvicorn app.main:app --reload
```

Optional, for the LLM policy layer:

```bash
ollama pull llama3.1:8b
cp .env.example .env
```

## The console

The engine decides; the console is where you watch it decide. It is a FastAPI
service wrapping the same package the tests exercise — no logic is duplicated,
and no recovery reasoning lives in the web layer.

**Live:** https://recoveriq-console.onrender.com

Three views:

**Decision bench.** Build a failure by hand — rail, provider code, message,
amount, bank, how badly that bank is currently failing, how close payday is —
and watch the diagnosis and the retry plan change as you move anything. The
plan is drawn on a logarithmic time axis against ghost marks at 1h, 24h and
72h, so the gap between what the agent does and what a fixed schedule does is
visible rather than argued.

The case worth trying first is the one it opens on: a `GATEWAY_ERROR` with the
message "Error", which tells you nothing. Drag the bank-health slider up and
around 3× the diagnosis flips from a transient gateway fault to a bank outage,
the wait stretches from eighteen minutes to a couple of hours, and the retry
routes to a different rail. Nothing in the provider's response changed.

**Failure queue.** The ledger, already read. Every row carries a cause, a
confidence and a planned action, and opening one shows the reasoning, the
context it decided from, and whether it got the cause right — the recorded
cause is used for scoring and is never visible to the classifier.

**Benchmark.** The strategy comparison, precomputed by
`scripts/build_app_stats.py` because scoring against the oracle takes minutes.

### Running it

```bash
pip install -r requirements.txt
pip install -e .
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000. Interactive API docs are at `/docs`.

The console ships with a small ledger in `app/data/` so a fresh clone runs with
no build step. To rebuild it, and the benchmark with it:

```bash
python -m recoveriq.generate -n 8000 -d 60 -o app/data
python scripts/build_app_stats.py --limit 1200
```

### Deploying

`render.yaml` is a Render blueprint: connect the repo at render.com and it
reads the file. The free plan spins down after 15 minutes idle and takes about
a minute to wake, which is worth knowing before a live demo — open it once
beforehand.

## Status

- [x] Failure taxonomy and recovery profiles
- [x] Recovery oracle with counterfactual resolution
- [x] Synthetic traffic generator
- [x] Behavioural test suite
- [x] Gateway error code catalog (ISO-8583 + NPCI)
- [x] Three-tier failure classifier
- [x] Retry policy agent with unit economics
- [x] Counterfactual evaluation harness
- [x] Robustness testing under model misspecification
- [x] Results report with charts
- [x] Web console: decision bench, failure queue, live benchmark
- [x] HTTP API over the engine, with tests
- [ ] Dunning message generation

## Design notes

**Why synthetic data.** Real payment failure data is not publicly available, and a recovery system evaluated only on the retries someone already made cannot demonstrate that a different strategy would have done better. The generator is calibrated to published aggregate benchmarks; every parameter sits in `taxonomy.py` where it can be audited and argued with.

**Why rules before LLM.** The rules baseline runs offline, costs nothing, and is deterministic — which makes it a fair comparison point. The LLM layer then has to prove it beats rules on the same harness rather than being assumed better because it is an LLM.


**On the classification problem.** Transactions carry only what a provider would actually return: a code and a free-text message. The canonical cause lives in `latent.csv` and is used exclusively for scoring. Message text is deliberately unreliable — 13% of failures carry a message with no signal, and roughly one in nine describes a different cause the same code could plausibly represent, modelling provider mislabelling. Without that noise the text tier scores a suspicious 100%, which flatters the system and would not survive contact with real traffic.

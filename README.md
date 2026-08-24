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

**2. Retry policy agent** — reads the recovery profile for the predicted cause and produces a plan: retry time, rail, and whether the dunning agent should speak. Runs rules-only by default; a local LLM via Ollama handles the ambiguous cases.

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
```

Optional, for the LLM policy layer:

```bash
ollama pull llama3.1:8b
cp .env.example .env
```

## Status

- [x] Failure taxonomy and recovery profiles
- [x] Recovery oracle with counterfactual resolution
- [x] Synthetic traffic generator
- [x] Behavioural test suite
- [x] Gateway error code catalog (ISO-8583 + NPCI)
- [x] Three-tier failure classifier
- [ ] Retry policy agent
- [ ] Route switcher and dunning agent
- [ ] Evaluation harness
- [ ] Dashboard

## Design notes

**Why synthetic data.** Real payment failure data is not publicly available, and a recovery system evaluated only on the retries someone already made cannot demonstrate that a different strategy would have done better. The generator is calibrated to published aggregate benchmarks; every parameter sits in `taxonomy.py` where it can be audited and argued with.

**Why rules before LLM.** The rules baseline runs offline, costs nothing, and is deterministic — which makes it a fair comparison point. The LLM layer then has to prove it beats rules on the same harness rather than being assumed better because it is an LLM.


**On the classification problem.** Transactions carry only what a provider would actually return: a code and a free-text message. The canonical cause lives in `latent.csv` and is used exclusively for scoring. Message text is deliberately unreliable — 13% of failures carry a message with no signal, and roughly one in nine describes a different cause the same code could plausibly represent, modelling provider mislabelling. Without that noise the text tier scores a suspicious 100%, which flatters the system and would not survive contact with real traffic.

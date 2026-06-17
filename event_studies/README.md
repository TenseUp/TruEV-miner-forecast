# Event Studies — Data

Catalyst event data for integrating event studies into the TruEV miner-signal
model. See `../EVENT_STUDY_PLAN.md` for the full methodology and integration plan.

## What's here

```
event_studies/
  build_catalyst_db.py     # reproducible generator (run to rebuild the CSVs)
  catalyst_events.csv      # MASTER: 23 dated exogenous catalysts, all 6 metals
  catalysts/<metal>_events.csv   # same data, split per metal
  raw/                     # (empty) drop scraped source pages / future pulls here
```

Rebuild anytime: `python3 build_catalyst_db.py`

## Why these events
The current model treats a *metal price move* as the "event." That's endogenous —
metal and miner prices co-move because both ride a common demand factor, so it
explains co-movement but barely forecasts (this is the README's lithium caveat).

These are **exogenous catalysts**: supply/demand shocks with hard dates that move
the metal for reasons *outside* the equity market — export bans, mine outages,
strikes, market halts, nationalizations, landmark price prints. They can lead the
equity reaction (real forecasting content) and they sidestep the endogeneity
critique. This is Phase 3 of the plan, gathered first per your instruction.

## Schema (`catalyst_events.csv`)
| Column | Meaning |
|---|---|
| `event_id` | stable ID (EVT001…) |
| `event_date` | market-reaction / announcement date, `YYYY-MM-DD` |
| `date_precision` | `exact` / `approx` (±few days) / `month` / `regime` (gradual move, dated at inflection) |
| `metal` | copper, nickel, lithium, cobalt, palladium, platinum |
| `event_type` | export_ban, export_relax, mine_suspension, mine_closure, market_halt, labor_protest, power_crisis, nationalization, sanctions, sanctions_risk, price_print, price_peak, price_regime |
| `metal_price_dir` | +1 bullish metal (supply cut / demand up), −1 bearish, 0 ambiguous |
| `miner_equity_dir` | expected sign for the **exposed miner basket** |
| `exposed_tickers` | basket members for that metal (mirrors `BASKET_MEMBERS`) |
| `title` / `description` | human-readable summary |
| `source_url` | provenance (one representative source per event) |

### Why two direction columns
`metal_price_dir` and `miner_equity_dir` can **diverge** when an event hits the
producer directly:
- **Chile lithium nationalization (2023-04-20):** lithium price ~0, but SQM/ALB −1.
- **DRC cobalt export ban (2025-02-22):** cobalt +1, but exporters can't ship → basket 0.
- **SA Stage-6 load shedding (2023-09-05):** PGM price +1, but SA producers' own
  output falls → basket 0.

This divergence is exactly the kind of structure a naive price-only event study
misses, and where event data should add forecasting value.

## Coverage (23 events)
nickel 5 · cobalt 5 · copper 5 · lithium 5 · palladium 2 · platinum 1
Span: 2014 → 2025. Skewed recent (better news coverage / data density).

## Honesty notes
- Dates are the **market-reaction/announcement** day where known (what matters for
  an event study), not necessarily the legal effective date. `date_precision`
  flags confidence — filter to `exact`/`approx` for the primary confirmatory family.
- `regime`/`price_peak` rows mark gradual moves; treat as context, not clean events.
- This is a **starter set**, not exhaustive. Natural extensions: Codelco/El Teniente
  copper outages, more Indonesia nickel oversupply prints, Zimbabwe/Russia PGM,
  Australian lithium curtailments (2024–25), and FMP earnings-date pulls for a
  corporate-event layer. Add them to `EVENTS` in `build_catalyst_db.py`.

## Built on this data → `../event_model_v8/`
The full event-study engine, model integration, Monte Carlo, and test suite that
consume this data live in **[../event_model_v8/](../event_model_v8/)** (see its
`REPORT.md`). Summary of what it found:
- Catalyst directional CAAR **+2.3%** in the [-1,+1]/[0,+5] windows, **BMP t≈2.2**,
  67–70% hit — a real, sign-correct, immediate reaction.
- Price-shock continuation is strong for copper/platinum/lithium, a **reversal**
  for palladium, none for cobalt (full ~30-yr daily history, thousands of events).
- Integrated as a monthly forecasting feature the event layer adds **no
  out-of-sample alpha** over existing price features (it de-risks slightly).
  Baseline stays deployable; event layer = validated confirmation/risk overlay.
- 18/18 correctness + no-lookahead + statistics tests pass.

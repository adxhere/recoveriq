"""
Build the RecoverIQ results report.

Runs the full evaluation and writes a single self-contained HTML file. No
server, no CDN dependency for layout, no build step: open it in a browser or
publish it with GitHub Pages.

The report leads with a logarithmic time ruler because that graphic is the
argument. A fixed schedule fires at three fixed moments; the actual optimal
retry moments scatter from two minutes to five days. The gap between those
two sets of marks is the recoverable revenue.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from recoveriq.classifier import Context, classify, classify_frame
from recoveriq.harness import format_results, run_evaluation
from recoveriq.policy import optimal_delay
from recoveriq.taxonomy import FailureCause, Rail, profile_for

# Design tokens. Financial instrumentation, not fintech marketing: cool paper,
# ink text, saffron reserved exclusively for recovered value.
TOKENS = {
    "paper": "#ECEDE9",
    "panel": "#FBFBF9",
    "ink": "#12161F",
    "ink_soft": "#4A5262",
    "rule": "#D3D5CE",
    "saffron": "#C8891A",
    "slate": "#7C8798",
    "teal": "#1F6F6B",
    "coral": "#B8443C",
}

HORIZON_MIN = 60.0 * 24 * 7
FIXED_MARKS = [(60.0, "1h"), (1440.0, "24h"), (4320.0, "72h")]

CAUSE_LABELS = {
    FailureCause.UPI_COLLECT_EXPIRED: "Collect request expired",
    FailureCause.OTP_DROPOFF: "Authentication abandoned",
    FailureCause.CARD_EXPIRED: "Card expired",
    FailureCause.INVALID_INSTRUMENT: "Invalid instrument",
    FailureCause.ISSUER_RISK_DECLINE: "Issuer risk decline",
    FailureCause.GATEWAY_TIMEOUT: "Gateway timeout",
    FailureCause.BANK_DOWNTIME: "Bank downtime",
    FailureCause.LIMIT_EXCEEDED: "Daily limit exceeded",
    FailureCause.MANDATE_FAILURE: "Mandate failure",
    FailureCause.INSUFFICIENT_FUNDS: "Insufficient funds",
}

TYPICAL_RAIL = {
    FailureCause.UPI_COLLECT_EXPIRED: Rail.UPI,
    FailureCause.OTP_DROPOFF: Rail.CARD,
    FailureCause.CARD_EXPIRED: Rail.CARD,
    FailureCause.INVALID_INSTRUMENT: Rail.UPI,
    FailureCause.ISSUER_RISK_DECLINE: Rail.CARD,
    FailureCause.GATEWAY_TIMEOUT: Rail.UPI,
    FailureCause.BANK_DOWNTIME: Rail.UPI,
    FailureCause.LIMIT_EXCEEDED: Rail.UPI,
    FailureCause.MANDATE_FAILURE: Rail.EMANDATE,
    FailureCause.INSUFFICIENT_FUNDS: Rail.UPI,
}


def fmt_delay(minutes: float) -> str:
    """Human-readable delay."""
    if minutes < 60:
        return f"{minutes:.0f} min"
    if minutes < 1440:
        return f"{minutes / 60:.1f} h"
    return f"{minutes / 1440:.1f} d"


def fmt_inr(value: float) -> str:
    """Rupees with Indian digit grouping."""
    whole = f"{value:,.0f}"
    return f"\u20b9{whole}"


def log_x(minutes: float, width: float, pad: float) -> float:
    """Map a delay onto a logarithmic axis."""
    lo, hi = math.log10(2.0), math.log10(HORIZON_MIN)
    v = math.log10(max(minutes, 2.0))
    return pad + (v - lo) / (hi - lo) * (width - 2 * pad)


def build_timing_ruler(ctx_template) -> str:
    """
    The signature graphic.

    Plots each cause at the moment the agent would retry it, against the three
    moments a fixed schedule fires. The spread is the argument.
    """
    width, pad = 980.0, 90.0
    row_h = 34.0
    causes = []
    for cause in FailureCause:
        ctx = ctx_template(TYPICAL_RAIL[cause])
        delay, _ = optimal_delay(cause, ctx)
        causes.append((cause, min(delay, HORIZON_MIN)))
    causes.sort(key=lambda c: c[1])

    height = 130.0 + row_h * len(causes)
    axis_y = 92.0
    t = TOKENS

    parts = [
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" xmlns="http://www.w3.org/2000/svg" '
        f'role="img" aria-label="Optimal retry timing by failure cause versus a fixed schedule" '
        f'class="ruler">'
    ]

    # Fixed-schedule columns, drawn first so causes sit on top.
    for minutes, label in FIXED_MARKS:
        x = log_x(minutes, width, pad)
        parts.append(
            f'<rect x="{x - 1:.1f}" y="{axis_y:.0f}" width="2.5" height="{height - axis_y - 26:.0f}" '
            f'fill="{t["coral"]}" opacity="0.22"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{axis_y - 14:.0f}" text-anchor="middle" '
            f'class="mark">{label}</text>'
        )

    parts.append(
        f'<text x="{pad:.0f}" y="{axis_y - 40:.0f}" class="eyebrow">'
        f'Fixed schedule fires here</text>'
    )

    # Axis ticks.
    for minutes, label in [(2, "2m"), (30, "30m"), (120, "2h"), (720, "12h"),
                           (2880, "2d"), (10080, "7d")]:
        x = log_x(minutes, width, pad)
        parts.append(
            f'<text x="{x:.1f}" y="{height - 8:.0f}" text-anchor="middle" class="tick">{label}</text>'
        )
    parts.append(
        f'<line x1="{pad:.0f}" y1="{height - 26:.0f}" x2="{width - pad:.0f}" '
        f'y2="{height - 26:.0f}" stroke="{t["rule"]}" stroke-width="1"/>'
    )

    # One row per cause.
    for i, (cause, delay) in enumerate(causes):
        y = axis_y + 24 + i * row_h
        x = log_x(delay, width, pad)
        profile = profile_for(cause)
        switches = profile.route_switch_gain >= 1.25
        colour = t["teal"] if switches else t["saffron"]

        parts.append(
            f'<line x1="{pad:.0f}" y1="{y:.1f}" x2="{x:.1f}" y2="{y:.1f}" '
            f'stroke="{t["rule"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{colour}" '
            f'style="--i:{i}" class="dot"/>'
        )
        anchor = "end" if x > width * 0.62 else "start"
        tx = x - 14 if anchor == "end" else x + 14
        parts.append(
            f'<text x="{tx:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}" class="cause">'
            f'{CAUSE_LABELS[cause]} <tspan class="delay">{fmt_delay(delay)}</tspan></text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def build_strategy_bars(results) -> str:
    """Recovery rate by strategy, with attempt cost shown alongside."""
    t = TOKENS
    order = ["fixed_1_24_72", "aggressive", "recoveriq"]
    names = {
        "fixed_1_24_72": "Fixed 1h / 24h / 72h",
        "aggressive": "Aggressive retry",
        "recoveriq": "RecoverIQ",
    }
    width, pad_l, pad_r = 980.0, 210.0, 205.0
    row_h, bar_h = 74.0, 26.0
    height = 40.0 + row_h * len(order)
    peak = max(results[k].recovery_rate for k in order)

    parts = [
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" xmlns="http://www.w3.org/2000/svg" '
        f'role="img" aria-label="Recovery rate and attempts by strategy" class="bars">'
    ]

    for i, key in enumerate(order):
        r = results[key]
        y = 24.0 + i * row_h
        span = (width - pad_l - pad_r) * (r.recovery_rate / peak)
        colour = t["saffron"] if key == "recoveriq" else t["slate"]

        parts.append(
            f'<text x="{pad_l - 18:.0f}" y="{y + 18:.0f}" text-anchor="end" class="barlabel">'
            f'{names[key]}</text>'
        )
        parts.append(
            f'<rect x="{pad_l:.0f}" y="{y:.0f}" width="{span:.1f}" height="{bar_h:.0f}" '
            f'fill="{colour}" rx="2" class="bar" style="--i:{i}"/>'
        )
        parts.append(
            f'<text x="{pad_l + span + 14:.1f}" y="{y + 18:.0f}" class="barvalue">'
            f'{r.recovery_rate * 100:.1f}%</text>'
        )
        # Attempt spend, drawn as a thin under-rule so cost reads next to yield.
        att_span = (width - pad_l - pad_r) * (
            r.attempts_made / max(results[k].attempts_made for k in order)
        )
        parts.append(
            f'<rect x="{pad_l:.0f}" y="{y + bar_h + 7:.0f}" width="{att_span:.1f}" height="5" '
            f'fill="{t["ink"]}" opacity="0.18" rx="2"/>'
        )
        parts.append(
            f'<text x="{pad_l + att_span + 14:.1f}" y="{y + bar_h + 13:.0f}" class="barsub">'
            f'{r.attempts_made:,} attempts \u00b7 {r.waste_rate * 100:.1f}% wasted</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def build_robustness(sweep: list[tuple[float, float]], baseline: float) -> str:
    """Recovery under increasing error in the agent's world model."""
    t = TOKENS
    width, height = 480.0, 250.0
    pad_l, pad_b, pad_t = 52.0, 40.0, 22.0
    max_noise = max(n for n, _ in sweep) or 1.0

    def px(n: float) -> float:
        return pad_l + (n / max_noise) * (width - pad_l - 26)

    def py(v: float) -> float:
        return pad_t + (1 - (v - 0.3) / 0.7) * (height - pad_t - pad_b)

    parts = [
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" xmlns="http://www.w3.org/2000/svg" '
        f'role="img" aria-label="Recovery rate as the agent\'s world model degrades" class="line">'
    ]

    by = py(baseline)
    parts.append(
        f'<line x1="{pad_l:.0f}" y1="{by:.1f}" x2="{width - 26:.0f}" y2="{by:.1f}" '
        f'stroke="{t["coral"]}" stroke-width="1.5" stroke-dasharray="4 4"/>'
    )
    parts.append(
        f'<text x="{width - 26:.0f}" y="{by - 9:.1f}" text-anchor="end" class="tick">'
        f'fixed schedule {baseline * 100:.0f}%</text>'
    )

    pts = " ".join(f"{px(n):.1f},{py(v):.1f}" for n, v in sweep)
    parts.append(
        f'<polyline points="{pts}" fill="none" stroke="{t["saffron"]}" stroke-width="2.5" '
        f'stroke-linejoin="round" class="trend"/>'
    )
    for n, v in sweep:
        parts.append(f'<circle cx="{px(n):.1f}" cy="{py(v):.1f}" r="4.5" fill="{t["saffron"]}"/>')
        parts.append(
            f'<text x="{px(n):.1f}" y="{height - pad_b + 18:.0f}" text-anchor="middle" '
            f'class="tick">{n * 100:.0f}%</text>'
        )
    parts.append(
        f'<text x="{px(sweep[0][0]):.1f}" y="{py(sweep[0][1]) - 14:.1f}" class="tick">'
        f'{sweep[0][1] * 100:.0f}%</text>'
    )
    parts.append(
        f'<text x="{px(sweep[-1][0]):.1f}" y="{py(sweep[-1][1]) - 14:.1f}" text-anchor="end" '
        f'class="tick">{sweep[-1][1] * 100:.0f}%</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def build_html(
    results, tiers: pd.DataFrame, sweep: list[tuple[float, float]],
    ruler: str, classifier_acc: float, baseline_acc: float, n_failures: int,
) -> str:
    """Assemble the full document."""
    t = TOKENS
    riq = results["recoveriq"]
    fixed = results["fixed_1_24_72"]
    rel = (riq.recovery_rate / fixed.recovery_rate - 1) * 100
    fewer = (1 - riq.attempts_made / fixed.attempts_made) * 100

    tier_rows = "".join(
        f"<tr><td>{r.tier}</td><td class='num'>{r.share:.1f}%</td>"
        f"<td class='num'>{r.accuracy:.1f}%</td></tr>"
        for r in tiers.itertuples()
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecoverIQ — payment recovery results</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {{
    --paper: {t['paper']}; --panel: {t['panel']}; --ink: {t['ink']};
    --ink-soft: {t['ink_soft']}; --rule: {t['rule']}; --saffron: {t['saffron']};
    --slate: {t['slate']}; --teal: {t['teal']}; --coral: {t['coral']};
    --display: "IBM Plex Sans Condensed", "Arial Narrow", sans-serif;
    --body: "IBM Plex Sans", system-ui, sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--paper); color: var(--ink);
    font-family: var(--body); font-size: 16px; line-height: 1.6;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 0 28px 96px; }}
  header {{ padding: 72px 0 40px; border-bottom: 2px solid var(--ink); }}
  .kicker {{
    font-family: var(--mono); font-size: 12px; letter-spacing: .14em;
    text-transform: uppercase; color: var(--ink-soft); margin: 0 0 18px;
  }}
  h1 {{
    font-family: var(--display); font-size: clamp(38px, 6vw, 68px);
    line-height: 1.02; letter-spacing: -.02em; margin: 0 0 20px; font-weight: 700;
  }}
  .thesis {{ font-size: 19px; max-width: 62ch; color: var(--ink-soft); margin: 0; }}
  .thesis strong {{ color: var(--ink); font-weight: 600; }}
  section {{ padding: 56px 0 0; }}
  h2 {{
    font-family: var(--display); font-size: 27px; font-weight: 600;
    letter-spacing: -.01em; margin: 0 0 6px;
  }}
  .lede {{ color: var(--ink-soft); max-width: 66ch; margin: 0 0 26px; }}
  .panel {{
    background: var(--panel); border: 1px solid var(--rule);
    padding: 26px 24px; overflow-x: auto;
  }}
  svg {{ display: block; width: 100%; height: auto; }}
  .ruler, .bars {{ min-width: 620px; }}
  .ruler .cause {{ font-family: var(--body); font-size: 13.5px; fill: var(--ink); }}
  .ruler .delay {{ font-family: var(--mono); font-size: 12px; fill: var(--ink-soft); }}
  .ruler .mark, .bars .barvalue {{
    font-family: var(--mono); font-size: 12.5px; fill: var(--coral); font-weight: 500;
  }}
  .ruler .tick, .line .tick {{ font-family: var(--mono); font-size: 11px; fill: var(--slate); }}
  .ruler .eyebrow {{
    font-family: var(--mono); font-size: 11px; letter-spacing: .12em;
    text-transform: uppercase; fill: var(--coral);
  }}
  .bars .barlabel {{ font-family: var(--body); font-size: 14px; fill: var(--ink); }}
  .bars .barvalue {{ fill: var(--ink); font-size: 15px; }}
  .bars .barsub {{ font-family: var(--mono); font-size: 11px; fill: var(--slate); }}
  .legend {{
    display: flex; gap: 22px; flex-wrap: wrap; font-size: 13px;
    color: var(--ink-soft); margin-top: 16px;
  }}
  .swatch {{
    display: inline-block; width: 10px; height: 10px; border-radius: 50%;
    margin-right: 7px; vertical-align: baseline;
  }}
  .figures {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 1px; background: var(--rule); border: 1px solid var(--rule); margin: 30px 0 0;
  }}
  .figure {{ background: var(--panel); padding: 22px 20px; }}
  .figure .n {{
    font-family: var(--display); font-size: 40px; font-weight: 700;
    line-height: 1; letter-spacing: -.02em; display: block;
  }}
  .figure .n.up {{ color: var(--saffron); }}
  .figure .lbl {{
    font-family: var(--mono); font-size: 11px; letter-spacing: .08em;
    text-transform: uppercase; color: var(--ink-soft); margin-top: 10px; display: block;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14.5px; }}
  th, td {{ text-align: left; padding: 11px 12px; border-bottom: 1px solid var(--rule); }}
  th {{
    font-family: var(--mono); font-size: 11px; letter-spacing: .08em;
    text-transform: uppercase; color: var(--ink-soft); font-weight: 400;
  }}
  td.num {{ font-family: var(--mono); text-align: right; }}
  tr:last-child td {{ border-bottom: none; }}
  .split {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 34px; align-items: start; }}
  .note {{
    border-left: 2px solid var(--rule); padding-left: 18px;
    color: var(--ink-soft); font-size: 15px;
  }}
  .note h3 {{
    font-family: var(--display); font-size: 16px; color: var(--ink);
    margin: 0 0 6px; font-weight: 600;
  }}
  .note + .note {{ margin-top: 22px; }}
  footer {{
    margin-top: 64px; padding-top: 26px; border-top: 1px solid var(--rule);
    font-family: var(--mono); font-size: 12px; color: var(--slate);
  }}
  .dot {{ opacity: 0; }}
  .bar {{ transform: scaleX(0); transform-origin: left center; }}
  .trend {{ stroke-dasharray: 900; stroke-dashoffset: 900; }}
  /* Paced for narration: the ten dots reveal over roughly two seconds, slow
     enough to name each cause as it lands. */
  .seen .dot {{ animation: pop .6s cubic-bezier(.2,.9,.3,1.2) forwards; animation-delay: calc(var(--i) * 175ms); }}
  .seen .bar {{ animation: grow .6s cubic-bezier(.2,.8,.3,1) forwards; animation-delay: calc(var(--i) * 110ms); }}
  .seen .trend {{ animation: draw 1.2s ease-out .15s forwards; }}
  @keyframes grow {{ to {{ transform: scaleX(1); }} }}
  @keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
  @keyframes pop {{ to {{ transform: scale(1); opacity: 1; }} }}
  @media (prefers-reduced-motion: reduce) {{
    .dot {{ opacity: 1; }}
    .bar {{ transform: scaleX(1); }}
    .trend {{ stroke-dashoffset: 0; }}
    .seen .dot, .seen .bar, .seen .trend {{ animation: none; }}
  }}
  @media (max-width: 720px) {{
    .split {{ grid-template-columns: 1fr; }}
    header {{ padding-top: 44px; }}
  }}
</style>
</head>
<body>
<div class="wrap">

<header>
  <p class="kicker">RecoverIQ · payment failure recovery · {datetime.now():%d %B %Y}</p>
  <h1>The retry schedule<br>is the bug.</h1>
  <p class="thesis">Fixed schedules fire at the same three moments for every failed payment.
  But an expired card needs a different <strong>rail</strong>, a bank outage needs
  <strong>ninety minutes</strong>, and an empty account needs <strong>next payday</strong>.
  Here is where each cause actually wants to be retried.</p>
</header>

<section>
  <h2>The gap</h2>
  <p class="lede">Ten failure causes, plotted at the moment RecoverIQ would retry them.
  The red columns are where a fixed schedule fires. Almost nothing lines up.</p>
  <div class="panel">{ruler}</div>
  <div class="legend">
    <span><span class="swatch" style="background:{t['saffron']}"></span>retry on the same rail</span>
    <span><span class="swatch" style="background:{t['teal']}"></span>switch rails to recover</span>
    <span><span class="swatch" style="background:{t['coral']};opacity:.5"></span>fixed schedule</span>
  </div>
</section>

<section>
  <h2>What that's worth</h2>
  <p class="lede">Every strategy scored against identical latent conditions, so differences
  are policy rather than luck. Thin bars show attempts spent.</p>
  <div class="panel">{build_strategy_bars(results)}</div>
  <div class="figures">
    <div class="figure">
      <span class="n up">+{rel:.0f}%</span>
      <span class="lbl">relative recovery</span>
    </div>
    <div class="figure">
      <span class="n">{fewer:.0f}%</span>
      <span class="lbl">fewer attempts</span>
    </div>
    <div class="figure">
      <span class="n">{riq.waste_rate * 100:.1f}%</span>
      <span class="lbl">wasted, from {fixed.waste_rate * 100:.0f}%</span>
    </div>
    <div class="figure">
      <span class="n">{fmt_inr(riq.value_per_attempt)}</span>
      <span class="lbl">per attempt, from {fmt_inr(fixed.value_per_attempt)}</span>
    </div>
  </div>
</section>

<section>
  <h2>Reading the failure</h2>
  <div class="split">
    <div>
      <p class="lede">Providers return a code and a scrap of text, not a reason.
      <span class="mono">UNKNOWN</span> is the most common code in this traffic, and ISO-8583
      <span class="mono">05</span> hides four different causes. The classifier resolves
      {classifier_acc:.1f}% of {n_failures:,} failures against a {baseline_acc:.1f}% code-only baseline.</p>
      <div class="panel">
        <table>
          <thead><tr><th>Tier</th><th class="num">Share</th><th class="num">Accuracy</th></tr></thead>
          <tbody>{tier_rows}</tbody>
        </table>
      </div>
    </div>
    <div>
      <div class="note">
        <h3>The signal isn't in the response</h3>
        <p>Telling a bank outage apart from an isolated decline works best by asking whether
        other customers on that bank are failing in the same twenty-minute window. That feature
        is computable from the ledger alone.</p>
      </div>
      <div class="note">
        <h3>Uncertainty is routed, not hidden</h3>
        <p>Low-confidence predictions are flagged rather than trusted. The agent shortens its
        first wait when unsure, buying information cheaply instead of committing to a
        multi-day plan that is wrong if the cause is wrong.</p>
      </div>
    </div>
  </div>
</section>

<section>
  <h2>When the model is wrong</h2>
  <div class="split">
    <div class="panel">{build_robustness(sweep, fixed.recovery_rate)}</div>
    <div>
      <p class="lede">The agent plans from believed recovery parameters. Corrupting those
      beliefs tests whether the gains come from calibration or from structure.</p>
      <div class="note">
        <h3>Structure, not calibration</h3>
        <p>At {sweep[-1][0] * 100:.0f}% parameter error the agent still recovers
        {sweep[-1][1] * 100:.1f}%, against the fixed schedule's {fixed.recovery_rate * 100:.1f}%.
        Knowing that an expired card needs another rail matters more than knowing any
        parameter precisely — which is what would survive contact with real traffic.</p>
      </div>
    </div>
  </div>
</section>

<footer>
  Synthetic traffic calibrated to Indian payment characteristics · {n_failures:,} failures scored ·
  counterfactual outcomes resolved deterministically · generated by scripts/build_report.py
</footer>

</div>
<script>
  // Charts animate when they scroll into view, not on page load, so a reader
  // arriving at the third section still sees it draw. Fires once per chart.
  (function () {{
    var charts = document.querySelectorAll('.panel');
    if (!('IntersectionObserver' in window)) {{
      charts.forEach(function (c) {{ c.classList.add('seen'); }});
      return;
    }}
    var io = new IntersectionObserver(function (entries) {{
      entries.forEach(function (e) {{
        if (e.isIntersecting) {{
          e.target.classList.add('seen');
          io.unobserve(e.target);
        }}
      }});
    }}, {{
      // A tall chart can be 25% visible the moment the page loads, which fired
      // the first one before the reader had scrolled anywhere. Requiring the
      // top edge to cross three-quarters of the viewport means every chart
      // animates when it is actually being looked at.
      threshold: 0,
      rootMargin: '0px 0px -25% 0px'
    }});
    charts.forEach(function (c) {{ io.observe(c); }});
  }})();
</script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RecoverIQ report.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reports/index.html"))
    parser.add_argument("--limit", type=int, default=1200)
    args = parser.parse_args()

    df = pd.read_csv(args.data / "transactions.csv", keep_default_na=False)
    latent = pd.read_csv(args.data / "latent.csv")

    if args.limit:
        keep = set(latent["txn_id"].head(args.limit))
        df = df[(df["status"] == "SUCCESS") | (df["txn_id"].isin(keep))]
        latent = latent[latent["txn_id"].isin(keep)]

    print("scoring classifier...")
    preds = classify_frame(df).merge(latent[["txn_id", "failure_cause"]], on="txn_id")
    correct = preds["predicted_cause"] == preds["failure_cause"]
    tiers = (
        preds.assign(correct=correct)
        .groupby("tier")
        .agg(n=("correct", "size"), accuracy=("correct", "mean"))
        .reset_index()
    )
    tiers["share"] = tiers["n"] / tiers["n"].sum() * 100
    tiers["accuracy"] *= 100
    order = {"code": 0, "text": 1, "context": 2}
    tiers = tiers.sort_values("tier", key=lambda c: c.map(order)).reset_index(drop=True)

    from recoveriq.error_codes import CODE_INDEX

    def best(code: str) -> str:
        entry = CODE_INDEX.get(code)
        return "GATEWAY_TIMEOUT" if entry is None else max(
            entry.causes.items(), key=lambda kv: kv[1]
        )[0].value

    failures = df[df["status"] == "FAILED"].merge(latent[["txn_id", "failure_cause"]], on="txn_id")
    baseline_acc = (failures["error_code"].map(best) == failures["failure_cause"]).mean() * 100

    print("scoring strategies...")
    results = run_evaluation(df, latent)

    print("running robustness sweep...")
    sweep = []
    for noise in (0.0, 0.2, 0.4, 0.6):
        r = run_evaluation(df, latent, belief_noise=noise)["recoveriq"]
        sweep.append((noise, r.recovery_rate))
        print(f"  noise {noise:.1f} -> {r.recovery_rate:.1%}")

    def ctx_template(rail: Rail) -> Context:
        return Context(
            rail=rail, amount_inr=3_500.0, issuer_bank="HDFC",
            attempted_at=datetime(2026, 1, 22, 15, 0),
            bank_failure_rate=0.42, bank_baseline_rate=0.14, days_to_salary=9.0,
            customer_segment="returning", prior_failures_30d=0, is_recurring=rail is Rail.EMANDATE,
        )

    html = build_html(
        results=results,
        tiers=tiers,
        sweep=sweep,
        ruler=build_timing_ruler(ctx_template),
        classifier_acc=correct.mean() * 100,
        baseline_acc=baseline_acc,
        n_failures=len(preds),
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"\nwrote {args.out}")
    print(format_results(results))


if __name__ == "__main__":
    main()

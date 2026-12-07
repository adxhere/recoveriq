/*
  RecoverIQ Console — client.

  Three views over one engine. The bench posts a hand-built failure and renders
  what comes back; the queue lists failures the engine has already read; the
  benchmark shows precomputed strategy scores.

  The only animation is the time track responding to input: markers slide to
  their new position so a change in the failure reads as a change in the plan.
*/

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const api = (path, opts) => fetch(path, opts).then((r) => {
    if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
    return r.json();
  });

  const state = { reference: null, selected: null, lastSim: null };

  /* ── status light ─────────────────────────────────────── */

  function status(kind, text) {
    const el = $("status");
    el.className = "status" + (kind ? ` is-${kind}` : "");
    $("status-text").textContent = text;
  }

  /* ── view switching ───────────────────────────────────── */

  document.querySelectorAll(".vs-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".vs-btn").forEach((b) => {
        const on = b === btn;
        b.classList.toggle("is-active", on);
        b.setAttribute("aria-selected", String(on));
      });
      document.querySelectorAll(".view").forEach((v) => {
        const on = v.id === `view-${btn.dataset.view}`;
        v.classList.toggle("is-active", on);
        v.hidden = !on;
      });
      if (btn.dataset.view === "queue" && !$("qbody").children.length) loadQueue();
      if (btn.dataset.view === "benchmark" && !$("bm-body").children.length) loadBenchmark();
    });
  });

  /* ── the time track ───────────────────────────────────── */

  const HORIZON = 60 * 24 * 7;      // seven days, in minutes
  const FIXED = [[60, "1h"], [1440, "24h"], [4320, "72h"]];
  const TICKS = [[2, "2m"], [30, "30m"], [120, "2h"], [720, "12h"], [2880, "2d"], [10080, "7d"]];
  const PAD_L = 44, PAD_R = 44, W = 900, AXIS_Y = 112;

  const logX = (min) => {
    const lo = Math.log10(2), hi = Math.log10(HORIZON);
    const v = Math.log10(Math.max(min, 2));
    return PAD_L + ((v - lo) / (hi - lo)) * (W - PAD_L - PAD_R);
  };

  const svgEl = (tag, attrs, text) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    return n;
  };

  // The static furniture is drawn once; only the markers move afterwards.
  function initTrack() {
    const svg = $("track");
    svg.innerHTML = "";

    FIXED.forEach(([min, label]) => {
      const x = logX(min);
      svg.appendChild(svgEl("line", {
        x1: x, y1: 34, x2: x, y2: AXIS_Y,
        stroke: "#D9594C", "stroke-width": 1.5, opacity: .28,
      }));
      svg.appendChild(svgEl("text", { x, y: 26, "text-anchor": "middle", class: "t-ghost" }, label));
    });

    svg.appendChild(svgEl("line", {
      x1: PAD_L, y1: AXIS_Y, x2: W - PAD_R, y2: AXIS_Y,
      stroke: "#2E3744", "stroke-width": 1,
    }));

    TICKS.forEach(([min, label]) => {
      svg.appendChild(svgEl("text", {
        x: logX(min), y: AXIS_Y + 20, "text-anchor": "middle", class: "t-axis",
      }, label));
    });

    const g = svgEl("g", { id: "track-marks" });
    svg.appendChild(g);
  }

  function drawTrack(attempts, originalRail) {
    const g = $("track-marks");
    if (!g) return;
    g.innerHTML = "";

    if (!attempts.length) {
      g.appendChild(svgEl("text", {
        x: W / 2, y: 74, "text-anchor": "middle", class: "t-axis",
      }, "no attempt worth making"));
      return;
    }

    attempts.forEach((a, i) => {
      const x = logX(a.delay_min);
      const y = 52 + i * 22;
      const colour = a.switched_rail ? "#3FAAA0" : "#E0A032";

      g.appendChild(svgEl("line", {
        class: "t-stem", x1: PAD_L, y1: y, x2: x, y2: y,
        stroke: "#2E3744", "stroke-width": 1,
      }));
      g.appendChild(svgEl("circle", {
        class: "t-dot", cx: x, cy: y, r: 9, fill: colour,
      }));
      g.appendChild(svgEl("text", {
        class: "t-num t-dot", x, y: y + 3.5, "text-anchor": "middle",
      }, String(i + 1)));

      const right = x > W * 0.66;
      g.appendChild(svgEl("text", {
        class: "t-axis t-stem",
        x: right ? x - 16 : x + 16, y: y + 4,
        "text-anchor": right ? "end" : "start",
        fill: "#A8B4C2",
      }, `${a.delay_label} · ${a.rail}`));
    });
  }

  /* ── bench ────────────────────────────────────────────── */

  function readForm() {
    return {
      rail: $("f-rail").value,
      error_code: $("f-code").value,
      error_message: $("f-message").value,
      amount_inr: Math.max(1, Number($("f-amount").value) || 1),
      issuer_bank: $("f-bank").value,
      bank_health_multiple: Number($("f-health").value),
      days_to_salary: Number($("f-salary").value),
      customer_segment: $("f-segment").value,
      prior_failures_30d: Number($("f-prior").value) || 0,
      is_recurring: $("f-recurring").checked,
      belief_noise: Number($("f-noise").value),
    };
  }

  function renderDiagnosis(d) {
    $("d-cause").textContent = d.cause_label;
    $("d-tier").textContent = `read from ${d.tier === "code" ? "the code" : d.tier === "text" ? "the message" : "context"}`;
    const pct = Math.round(d.confidence * 100);
    const fill = $("d-conffill");
    fill.style.width = `${pct}%`;
    fill.classList.toggle("is-low", d.needs_review);
    $("d-conf").textContent = `${pct}% confident`;
    $("d-flag").textContent = d.needs_review ? "— flagged for review" : "";
    $("d-reason").textContent = d.reason;
    $("d-shape").textContent = `${d.profile.shape_label}. ${d.profile.description}`;
  }

  function renderAttempts(plan) {
    const box = $("attempts");
    box.innerHTML = "";

    if (plan.suppressed) {
      box.className = "";
      const p = document.createElement("div");
      p.className = "suppressed";
      p.textContent = `No retry. ${plan.reasoning}`;
      box.appendChild(p);
      return;
    }

    box.className = "attempts";
    plan.attempts.forEach((a) => {
      const row = document.createElement("div");
      row.className = "attempt" + (a.switched_rail ? " is-switch" : "");

      const n = document.createElement("span");
      n.className = "attempt-n";
      n.textContent = a.index;

      const when = document.createElement("div");
      when.className = "attempt-when";
      when.innerHTML = `<b></b><span></span>`;
      when.querySelector("b").textContent = a.delay_label;
      when.querySelector("span").textContent = a.rail;

      const why = document.createElement("div");
      why.className = "attempt-why";
      if (a.switched_rail) {
        const t = document.createElement("span");
        t.className = "tag";
        t.textContent = "switch rail";
        why.appendChild(t);
      }
      if (a.send_nudge) {
        const t = document.createElement("span");
        t.className = "tag tag-nudge";
        t.textContent = "message customer";
        why.appendChild(t);
      }
      // A repeat attempt carries the same reasoning as the one before it.
      // Saying so once is informative; saying it three times looks broken.
      why.appendChild(document.createTextNode(
        a.repeats_previous
          ? `same reasoning, spaced out to attempt ${a.index}`
          : a.rationale
      ));

      row.append(n, when, why);
      box.appendChild(row);
    });

    if (plan.reasoning && plan.reasoning !== "standard plan") {
      const note = document.createElement("div");
      note.className = "attempt";
      note.innerHTML = `<span></span><div class="attempt-when dim"></div><div class="attempt-why dim"></div>`;
      note.querySelector(".attempt-when").textContent = "note";
      note.querySelector(".attempt-why").textContent = plan.reasoning;
      box.appendChild(note);
    }
  }

  function renderVersus(ours, baseline) {
    const el = $("versus");
    const line = (a) => `${a.delay_label.padEnd(9)} ${a.rail}${a.send_nudge ? " + message" : ""}`;
    const ourList = ours.suppressed
      ? ["nothing — not worth the fee"]
      : ours.attempts.map(line);
    const baseList = baseline.attempts.map(line);

    el.innerHTML = `
      <h3>Against a fixed schedule</h3>
      <div class="vs-grid">
        <div class="vs-col is-ours">
          <h4>RecoverIQ</h4>
          <ul>${ourList.map((t) => `<li></li>`).join("")}</ul>
          <span class="cost"></span>
        </div>
        <div class="vs-col">
          <h4>Fixed 1h / 24h / 72h</h4>
          <ul>${baseList.map(() => `<li></li>`).join("")}</ul>
          <span class="cost"></span>
        </div>
      </div>`;

    const cols = el.querySelectorAll(".vs-col");
    cols[0].querySelectorAll("li").forEach((li, i) => { li.textContent = ourList[i]; });
    cols[1].querySelectorAll("li").forEach((li, i) => { li.textContent = baseList[i]; });
    cols[0].querySelector(".cost").textContent = `₹${ours.total_cost_inr.toFixed(2)} in fees`;
    cols[1].querySelector(".cost").textContent = `₹${baseline.total_cost_inr.toFixed(2)} in fees`;
  }

  // The sticky narrow-screen summary: cause plus the first action, nothing more.
  function renderMini(d, plan) {
    $("m-cause").textContent = d.cause_label;
    const first = plan.attempts[0];
    $("m-plan").textContent = plan.suppressed
      ? "no retry"
      : `${first.delay_label} · ${first.rail}`;
  }

  let simTimer = null;
  function runSimulation() {
    clearTimeout(simTimer);
    simTimer = setTimeout(async () => {
      status("busy", "deciding");
      try {
        const body = readForm();
        const r = await api("/api/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        state.lastSim = r;
        renderDiagnosis(r.diagnosis);
        drawTrack(r.plan.attempts, r.context.rail);
        renderAttempts(r.plan);
        renderVersus(r.plan, r.baseline_plan);
        renderMini(r.diagnosis, r.plan);
        status("live", "live");
      } catch (err) {
        status("error", "engine unreachable");
        $("d-reason").textContent = `Could not reach the engine: ${err.message}. Refresh to retry.`;
      }
    }, 90);
  }

  /* ── form wiring ──────────────────────────────────────── */

  function codesForRail(rail) {
    return state.reference.codes.filter((c) => c.rails.includes(rail));
  }

  function fillCodes() {
    const rail = $("f-rail").value;
    const sel = $("f-code");
    const prev = sel.value;
    sel.innerHTML = "";
    const codes = codesForRail(rail);
    codes.forEach((c) => {
      const o = document.createElement("option");
      o.value = c.code;
      o.textContent = c.ambiguous ? `${c.code} — ambiguous` : c.code;
      sel.appendChild(o);
    });
    sel.value = codes.some((c) => c.code === prev) ? prev : codes[0].code;
    describeCode();
  }

  function describeCode() {
    const code = $("f-code").value;
    const entry = state.reference.codes.find((c) => c.code === code);
    const hint = $("code-hint");
    if (!entry) { hint.textContent = ""; return; }
    if (entry.ambiguous) {
      const names = entry.causes.map((c) => c.label).join(", ");
      hint.textContent = `This one code covers ${entry.causes.length} causes: ${names}. Lookup alone cannot settle it.`;
      hint.className = "hint is-warn";
    } else {
      hint.textContent = `${entry.provider} code, maps to one cause.`;
      hint.className = "hint";
    }
  }

  function wireForm() {
    const form = $("failure-form");

    $("f-rail").addEventListener("change", () => { fillCodes(); runSimulation(); });
    $("f-code").addEventListener("change", () => { describeCode(); runSimulation(); });

    $("f-health").addEventListener("input", () => {
      const v = Number($("f-health").value);
      $("health-out").textContent = v === 1 ? "normal" : `${v.toFixed(1)}× normal`;
    });
    $("f-salary").addEventListener("input", () => {
      const v = Number($("f-salary").value);
      $("salary-out").textContent = v === 0 ? "payday today" : v === 1 ? "tomorrow" : `${v} days`;
    });
    $("f-noise").addEventListener("input", () => {
      const v = Number($("f-noise").value);
      $("noise-out").textContent = v === 0 ? "none" : `±${Math.round(v * 100)}%`;
    });

    form.addEventListener("input", runSimulation);
    form.addEventListener("change", runSimulation);
    form.addEventListener("submit", (e) => e.preventDefault());
  }

  /* ── queue ────────────────────────────────────────────── */

  async function loadQueue() {
    const body = $("qbody");
    body.innerHTML = `<tr><td colspan="6" class="empty">Reading the ledger.</td></tr>`;

    const params = new URLSearchParams({ limit: "60" });
    if ($("q-cause").value) params.set("cause", $("q-cause").value);
    if ($("q-rail").value) params.set("rail", $("q-rail").value);
    if ($("q-flagged").checked) params.set("flagged_only", "true");

    try {
      const r = await api(`/api/queue?${params}`);
      $("queue-count").textContent =
        `${r.returned} shown of ${r.total_failures.toLocaleString()} failed payments.`;
      body.innerHTML = "";

      if (!r.items.length) {
        body.innerHTML = `<tr><td colspan="6" class="empty">Nothing matches those filters. Widen them to see failures.</td></tr>`;
        return;
      }

      r.items.forEach((it) => {
        const tr = document.createElement("tr");
        tr.tabIndex = 0;
        tr.dataset.id = it.txn_id;

        const cells = [
          ["mono dim", it.txn_id.replace("txn_", "")],
          ["mono", it.error_code],
          [null, null],
          ["num", `${Math.round(it.confidence * 100)}%`],
          ["num", `₹${it.amount_inr.toLocaleString("en-IN", { maximumFractionDigits: 0 })}`],
          [null, null],
        ];

        cells.forEach(([cls, text], i) => {
          const td = document.createElement("td");
          if (cls) td.className = cls;

          if (i === 2) {
            const d = document.createElement("div");
            d.className = "cause-cell" + (it.needs_review ? " is-low" : "");
            const bead = document.createElement("span");
            bead.className = "bead";
            d.append(bead, document.createTextNode(it.cause_label));
            td.appendChild(d);
          } else if (i === 5) {
            const s = document.createElement("span");
            s.className = "act"
              + (it.action === "suppressed" ? " is-supp" : "")
              + (it.switches_rail ? " is-switch" : "");
            s.textContent = it.action === "suppressed" ? "no retry — not worth it" : it.action;
            td.appendChild(s);
          } else {
            td.textContent = text;
          }
          tr.appendChild(td);
        });

        const open = () => openDetail(it.txn_id, tr);
        tr.addEventListener("click", open);
        tr.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); }
        });
        body.appendChild(tr);
      });
    } catch (err) {
      body.innerHTML = `<tr><td colspan="6" class="empty">Could not load the queue: ${err.message}</td></tr>`;
    }
  }

  async function openDetail(txnId, tr) {
    document.querySelectorAll(".qtable tbody tr").forEach((r) => r.classList.remove("is-sel"));
    if (tr) tr.classList.add("is-sel");

    const drawer = $("drawer");
    const body = $("drawer-body");
    drawer.hidden = false;
    body.innerHTML = `<p class="empty">Loading.</p>`;

    try {
      const d = await api(`/api/payment/${encodeURIComponent(txnId)}`);
      const c = d.context;
      const att = d.plan.suppressed
        ? `<div class="suppressed">No retry. ${d.plan.reasoning}</div>`
        : d.plan.attempts.map((a) =>
            `<li>${a.delay_label} &middot; ${a.rail}${a.send_nudge ? " + message" : ""}</li>`).join("");

      body.innerHTML = `
        <div class="dsec">
          <h3>What the provider returned</h3>
          <div class="rawbox">
            <b>${d.raw.error_code}</b><br>${d.raw.error_message || "(no message)"}
          </div>
        </div>

        <div class="dsec">
          <h3>Read as</h3>
          <p class="cause" style="font-size:22px">${d.diagnosis.cause_label}</p>
          <p class="confline">${Math.round(d.diagnosis.confidence * 100)}% confident, from ${d.diagnosis.tier}</p>
          <p class="reason">${d.diagnosis.reason}</p>
        </div>

        ${d.ground_truth ? `
        <div class="dsec">
          <div class="truth ${d.ground_truth.correct ? "is-ok" : "is-miss"}">
            ${d.ground_truth.correct
              ? "Correct — this matches the recorded cause."
              : `Wrong — it was actually ${d.ground_truth.label}.`}
          </div>
        </div>` : ""}

        <div class="dsec">
          <h3>Plan</h3>
          <div class="vs-col is-ours"><ul>${att}</ul>
            <span class="cost">&#8377;${d.plan.total_cost_inr.toFixed(2)} in fees against
            &#8377;${d.baseline_plan.total_cost_inr.toFixed(2)} for a fixed schedule</span>
          </div>
        </div>

        <div class="dsec">
          <h3>Context it decided from</h3>
          <dl class="kv">
            <dt>Rail</dt><dd>${c.rail}</dd>
            <dt>Amount</dt><dd>&#8377;${c.amount_inr.toLocaleString("en-IN")}</dd>
            <dt>Bank</dt><dd>${c.issuer_bank}</dd>
            <dt>Bank health</dt><dd>${c.outage_signal}&times; its baseline</dd>
            <dt>Days to payday</dt><dd>${c.days_to_salary}</dd>
            <dt>Customer</dt><dd>${c.customer_segment}</dd>
            <dt>Recent failures</dt><dd>${c.prior_failures_30d}</dd>
          </dl>
        </div>`;
    } catch (err) {
      body.innerHTML = `<p class="empty">Could not load that payment: ${err.message}</p>`;
    }
  }

  $("drawer-close").addEventListener("click", () => { $("drawer").hidden = true; });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") $("drawer").hidden = true;
  });

  /* ── benchmark ────────────────────────────────────────── */

  async function loadBenchmark() {
    const el = $("bm-body");
    el.innerHTML = `<p class="empty">Loading scores.</p>`;

    try {
      const s = await api("/api/stats");
      if (s.available === false) {
        el.innerHTML = `<p class="empty">No benchmark has been computed yet. Run <span class="mono">python scripts/build_app_stats.py</span> to generate one.</p>`;
        return;
      }

      const peak = Math.max(...s.strategies.map((x) => x.recovery_rate));
      el.innerHTML = s.strategies.map((x) => `
        <div class="bmrow ${x.key === "recoveriq" ? "is-ours" : ""}">
          <div class="bmrow-top">
            <span class="bmrow-name">${x.label}</span>
            <span class="bmrow-val">${(x.recovery_rate * 100).toFixed(1)}%</span>
          </div>
          <div class="bmbar"><div class="bmbar-fill" style="width:${(x.recovery_rate / peak) * 100}%"></div></div>
          <div class="bmrow-sub">${x.attempts.toLocaleString()} attempts &middot;
            ${(x.waste_rate * 100).toFixed(1)}% wasted &middot;
            &#8377;${Math.round(x.value_per_attempt).toLocaleString("en-IN")} recovered per attempt</div>
        </div>`).join("") + `
        <div class="bmfig">
          <div><span class="n up">+${s.headline.relative_gain_pct.toFixed(0)}%</span><span class="l">relative recovery</span></div>
          <div><span class="n">${s.headline.fewer_attempts_pct.toFixed(0)}%</span><span class="l">fewer attempts</span></div>
          <div><span class="n">${(s.headline.waste_after * 100).toFixed(1)}%</span><span class="l">wasted, from ${(s.headline.waste_before * 100).toFixed(0)}%</span></div>
          <div><span class="n">${s.headline.classifier_accuracy.toFixed(1)}%</span><span class="l">cause read correctly</span></div>
        </div>
        <p class="panel-note" style="margin-top:22px">
          Scored on ${s.meta.failures.toLocaleString()} failures.
          At ${(s.robustness.at(-1).noise * 100).toFixed(0)}% error in the agent's own recovery model it still
          recovers ${(s.robustness.at(-1).recovery_rate * 100).toFixed(1)}%, so the gain comes from
          structure rather than precise calibration.
        </p>`;
    } catch (err) {
      el.innerHTML = `<p class="empty">Could not load the benchmark: ${err.message}</p>`;
    }
  }

  ["q-cause", "q-rail", "q-flagged"].forEach((id) =>
    $(id).addEventListener("change", loadQueue));

  /* ── boot ─────────────────────────────────────────────── */

  async function boot() {
    initTrack();
    status("busy", "connecting");

    try {
      state.reference = await api("/api/reference");
    } catch (err) {
      status("error", "engine unreachable");
      $("d-reason").textContent = "Could not reach the engine. Is the server running?";
      return;
    }

    const ref = state.reference;

    const fill = (sel, values, labels) => {
      sel.innerHTML = "";
      values.forEach((v, i) => {
        const o = document.createElement("option");
        o.value = v;
        o.textContent = labels ? labels[i] : v;
        sel.appendChild(o);
      });
    };

    fill($("f-rail"), ref.rails);
    fill($("f-bank"), ref.banks);
    fill($("f-segment"), ref.segments, ref.segments.map((s) => s.replace("_", " ")));
    $("f-segment").value = "returning";

    ref.causes.forEach((c) => {
      const o = document.createElement("option");
      o.value = c.cause;
      o.textContent = c.label;
      $("q-cause").appendChild(o);
    });
    ref.rails.forEach((r) => {
      const o = document.createElement("option");
      o.value = r;
      o.textContent = r;
      $("q-rail").appendChild(o);
    });

    // Open on the case that makes the point: a code that says nothing, on a
    // bank that is quietly falling over.
    $("f-rail").value = "UPI";
    fillCodes();
    $("f-code").value = "GATEWAY_ERROR";
    $("f-message").value = "Error";
    $("f-health").value = "4";
    $("health-out").textContent = "4.0× normal";
    describeCode();

    wireForm();
    runSimulation();
  }

  boot();
})();

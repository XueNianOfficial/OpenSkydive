async input => {
  "use strict";
  // Run only in the separately approved, isolated browser. No access to viewer closures.
  const expected = JSON.parse(input);
  const id = key => document.getElementById(key);
  const all = (root, selector) => Array.from(root.querySelectorAll(selector));
  const get = (root, selector) => {
    const found = all(root, selector);
    if (found.length !== 1) throw Error(`Expected one ${selector}, got ${found.length}`);
    return found[0];
  };
  const data = JSON.parse(id("evidence").textContent);
  const byName = Object.fromEntries(data.bundle.sessions.map(s => [s.name, s]));
  const report = data.bundle.report;
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  const arms = ["C", "F"];
  const index = () => Number(id("position").dataset.index);
  const elapsed = () => Number(id("elapsed").dataset.ns);
  const present = value => value !== undefined && value !== null;
  const ms = ns => present(ns) ? (ns / 1000000).toFixed(3) : "—";
  const panel = arm => get(id("comparison"), `article[data-arm="${arm}"]`);
  let count;

  function check(ok, message) {
    if (!ok) throw Error(`${document.documentElement.lang} ${id("anchor").value} ${index()}: ${message}`);
  }
  function same(actual, reference, message) {
    check(JSON.stringify(actual) === JSON.stringify(reference), message);
  }
  function choose(target, value) {
    const el = id(target);
    el.value = String(value);
    check(el.value === String(value), `bad option ${target}`);
    el.dispatchEvent(new Event("change", {bubbles:true}));
  }
  function key(target, value) {
    target.dispatchEvent(new KeyboardEvent("keydown", {key:value, bubbles:true, cancelable:true}));
  }
  function range(ns) {
    id("clock").value = String(ns);
    id("clock").dispatchEvent(new Event("input", {bubbles:true}));
    check(elapsed() === ns, "slider rounded or clamped");
  }
  function expand(el) {
    if (!el.open) {
      el.open = true;
      el.dispatchEvent(new Event("toggle"));
    }
  }
  function raw(root, label) {
    const box = get(root, `details[data-raw="${label}"]`);
    expand(box);
    const text = get(box, "pre").textContent;
    check(text !== "" && text !== "undefined", `empty ${label}`);
    count.raw++;
    return JSON.parse(text);
  }
  const cells = row => Array.from(row.cells, c => c.textContent);
  const rows = (root, selector) => all(get(root, selector), "tbody tr").map(cells);
  const attr = (root, field) => all(root, `[data-${field}]`).map(e => e.dataset[field]);
  const origin = r => id("anchor").value === "arrival" ? r.times.arrival : r.due;
  function keyboardWalk() {
    const p = index();
    key(document.body, "n");
    check(index() === (p + 1) % 240, "next request key");
    key(document.body, "P");
    check(index() === p, "previous request key");
    key(id("clock"), "n");
    check(index() === p, "navigation stole input focus");
  }
  function overview(lang) {
    const english = lang === "en";
    check(document.documentElement.lang === lang && document.title.includes(english ? "Paired replay" : "配对回放"),
      "language state");
    check(id("language").textContent === (english ? "简体中文" : "English"), "language button");
    check(id("credits").textContent.includes(expected.evidence), "wrong evidence identity");
    check(id("summary").dataset.decision === (data.synthetic ? "fixture" :
      report.eligible_for_review ? "review" : "retain"), "wrong recommendation");
    check(id("notice").hidden === !(data.synthetic || !report.gates.complete || !report.gates.supervision),
      "missing audit warning");
    if (data.synthetic) check(id("notice").textContent.includes(english ? "Artificial fixture" : "人工事件表"),
      "fixture presented as an experiment");
    for (const metric of ["Y","T_a","T_d","first30_a"]) {
      const box = get(id("totals"), `[data-metric="${metric}"]`);
      for (const arm of arms) {
        const total = expected.pairs.reduce((sum, p) =>
          sum + byName[p + arm].rows.reduce((n,r) => n + r[metric], 0), 0);
        check(get(box, `.${arm.toLowerCase()}`).textContent === `${arm} ${total}/240`, `different ${metric}`);
      }
    }
    const labels = ["harm","clear","unknown"];
    const matrix = rows(id("summary"), "[data-safety]").map(r => r.slice(1).map(Number));
    same(matrix, labels.map(c => labels.map(f => report.harm_pairs.C_by_F[c][f])), "safety matrix");
    check(matrix.flat().reduce((a,b) => a + b, 0) === 240, "lost safety pair");
    const safety = r => !r.side_effects_known || Object.values(r.harm).flat().some(k => k.startsWith("unknown"))
      ? 2 : Object.keys(r.harm).length ? 0 : 1;
    const fromRows = labels.map(() => [0,0,0]);
    for (const pair of expected.pairs) {
      const [c,f] = arms.map(a => byName[pair + a].rows);
      for (let i = 0; i < 20; i++) fromRows[safety(c[i])][safety(f[i])]++;
    }
    same(matrix, fromRows, "safety grid differs from individual requests");
    const changes = arms.flatMap(arm => ["U","V"].map(code => {
      const assigned = expected.pairs.flatMap(p => byName[p + arm].rows.filter(r => r.code === code));
      const known = assigned.map(r => r.revision).filter(present);
      const hits = tag => known.filter(r => r.interruption === tag).length;
      const count = hits("before_input") + (code === "U" ? hits("partial_input") : 0);
      return [`${arm} · ${code === "U" ? "X → U" : "O → V"}`, assigned.length, known.length, assigned.length - known.length,
        hits("before_input"), hits("partial_input"), hits("wait"), hits("delivery_unknown"), count].map(String);
    }));
    same(rows(id("summary"), "[data-replacements]"), changes, "revision summary vs. scheduled rows");
    if (data.bundle.sessions.every(s => s.verified)) {
      const table = rows(id("summary"), "[data-costs]");
      const keys = ["capture","cpu","lifetime_cpu","reader","uncovered","unpublished"];
      const sums = keys.map(k => {
        const [c,f] = arms.map(a => expected.pairs.reduce((total,p) => total + byName[p+a].cost[k], 0));
        return [k.endsWith("cpu") ? `${k} · ns` : k, String(c), String(f), String(f-c)];
      });
      same(table, sums, "aggregate costs differ from sessions");
    } else check(!id("summary").querySelector("[data-costs]") && report.costs === null, "partial aggregate cost");
    for (const [anchor, code] of [["arrival","a"],["d","d"]]) {
      const rank = v => present(v) ? ms(v) : english ? "Not reached" : "未达到";
      const totals = arms.map(arm => {
        const s = report.arms[arm].completion[code];
        return [arm, `${s.available.observed}/240`, String(s.curve["30"]), String(s.service),
          rank(s.full_p50), rank(s.full_p95)];
      });
      same(rows(id("summary"), `[data-completion="${anchor}"]`), totals, "full denominator ranks");
      const stages = ["registered","first_capture","first_signal","read","proposal","issue","open_issue",
        "open_sent","accept","apply","comparison_end","commit","release","completion"];
      const latencies = rows(id("summary"), `[data-latencies="${anchor}"]`);
      same(latencies.map(r => r.slice(1)), stages.map(stage => ["C","F","delta"].map(side => {
        const group = report.clocks[anchor][stage][side];
        return `${group.observed} · ${ms(group.p50)} / ${ms(group.p95)}`;
      })), "conditional clocks");
    }
    same(raw(id("summary"), "report"), report, "report text");
    check(raw(id("summary"), "pins").evidence === expected.evidence, "displayed receipt identity");
    for (const d of all(id("summary"), "details")) d.open = false;
    check(id("pair").options.length === 12, "pair count");
    same(Array.from(id("filter").options, o => o.value).sort(), Object.keys(expected.filters).sort(), "filters");
    for (const [name, matches] of Object.entries(expected.filters)) {
      choose("filter", name);
      check(id("position").dataset.matches === matches.join(","), `filter membership: ${name}`);
      check(id("filter").selectedOptions[0].text.endsWith(`(${matches.length})`), `filter count: ${name}`);
      check(id("next").disabled === !matches.length && id("previous").disabled === !matches.length,
        "empty filter");
      if (matches.length) {
        const current = index(), pos = matches.indexOf(current);
        check(pos >= 0, `filter skipped eligible request: ${name}`);
        id("next").click();
        check(index() === matches[(pos + 1) % matches.length], `wrong filter successor: ${name}`);
        id("previous").click();
        check(index() === current, `wrong filter predecessor: ${name}`);
      }
      const field = id("position").dataset.matches;
      const n = field ? field.split(",").length : 0;
      const item = count.filter_cases[name] = {matched:n, excluded:expected.pairs.length * 20 - n, navigated:n > 0};
      const reference = expected.filter_cases[name];
      check(item.matched === reference.matched && item.excluded === reference.excluded &&
        item.navigated === reference.navigated, `filter positive and negative cases: ${name}`);
      count.filters++;
    }
    same(Object.keys(count.filter_cases).sort(), Object.keys(expected.filter_cases).sort(), "filter coverage");
    choose("filter", "all");
    keyboardWalk();
  }
  function clocks(root, s, r) {
    same(attr(root, "stage").sort(), expected.clocks, "missing clock column");
    for (const item of all(root, "[data-stage]")) {
      const stamp = r.times[item.dataset.stage];
      const rel = start => present(stamp) && present(start) ? ms(stamp - start) : "—";
      const row = item.closest("tr");
      same(cells(row).slice(1), [ms(stamp), rel(r.due), rel(r.times.arrival)], "stage clock conversion");
      const button = item.querySelector("button");
      check(present(stamp) === !!button, "invented or missing endpoint");
      if (button) {
        check(Number(button.dataset.at) === stamp, "changed T0 stamp");
        check(button.disabled === !(s.verified && present(origin(r))), "unverified seek enabled");
      }
      count.clocks++;
    }
  }
  function events(root, name, values) {
    const box = get(root, `[data-events="${name}"]`);
    same(attr(box, "event"), values.map(e => `${name}:${e.id}`), `event order: ${name}`);
    same(raw(box, name), values, `event contents: ${name}`);
    count.events += values.length;
  }
  function linked(root, s, r) {
    const base = origin(r);
    const buttons = all(root, "button[data-at],button[data-frame]").filter(b => !b.closest(".framebox"));
    for (const b of buttons) {
      check(!b.disabled, "verified jump disabled");
      b.click();
      if (b.dataset.frame !== undefined) {
        const seq = Number(b.dataset.frame);
        check(Number(root.dataset.seq) === seq && elapsed() + base === s.frames[seq - 1].end_ns,
          "wrong linked frame or completion time");
        count.links++;
      } else {
        check(elapsed() + base === Number(b.dataset.at), "wrong linked host clock");
        count.seeks++;
      }
    }
    id("zero").click();
    if (id("full").checked) id("full").click();
  }
  function auditPanel(root, s, r) {
    check(root.dataset.session === s.name && Number(root.dataset.request) === r.request
      && root.dataset.version === String(r.version ?? "") && root.dataset.status === r.status,
      "wrong panel ownership");
    same(raw(root, "request"), r, "per-request record");
    check(!/\b(undefined|NaN|Infinity)\b/.test(root.textContent), "non-value rendered");
    const metrics = all(root, ".metric b").map(e => e.textContent);
    same(metrics.slice(0,4), [`${r.Y} / ${r.T_a} / ${r.T_d}`, ms(r.completion_a), ms(r.completion_d),
      present(r.times.issue) && present(r.times.arrival) ? ms(r.times.issue - r.times.arrival) : "—"],
      "clock or score missingness");
    clocks(root, s, r);
    count.panels++;
    if (!s.verified) {
      check(typeof s.has_origin === "boolean" && root.dataset.hostOrigin === (s.has_origin ? "T0" : "missing"),
        "wrong unverified host origin");
      if (!s.has_origin) check(!Object.keys(r.times).length, "unanchored request clock");
      check(!root.querySelector(".framebox,img,[data-frame],[data-action],[data-call],[data-raw=models]"),
        "partial result has playback or model claims");
      check(!r.Y && !r.T_a && !r.T_d && !root.querySelector("[data-at]:enabled"), "unverified credit or seek");
      if (s.sender) {
        const box = get(root, "details[data-sender]");
        const anchored = s.sender.anchored;
        check(anchored === s.has_origin && box.dataset.sender === (anchored ? "T0" : "relative") &&
          r.sender_prefix === s.sender.releases.length, "different release anchor or length");
        const english = document.documentElement.lang === "en";
        const message = anchored ? (english ? "session T0" : "本会话 T0") :
          (english ? "Host T0 is missing" : "缺少主机 T0");
        check(get(box, "p").textContent.includes(message), "misleading release clock");
        check(!box.querySelector("[data-at],[data-frame]"), "partial releases gained a seek");
        if (r.request === 0) {
          same(raw(box, "sender"), s.sender, "partial release evidence");
          same(rows(box, "table"), s.sender.releases.map(d => [
            String(d.serial), String(d.slot), d.kind,
            ...[d.due,d.wake,d.inserted,d.notified,d.notify_end].map(v => (v / 1000000).toFixed(6))
          ]), "release order or clock precision");
          count.sender_prefixes++;
          count.sender_messages += s.sender.releases.length;
        } else {
          check(!box.querySelector("table,[data-raw=sender]") &&
            get(box, "[data-sender-link]").dataset.senderLink === s.name, "misplaced session release history");
        }
      } else check(!root.querySelector("[data-sender],[data-raw=sender]"), "invented partial release history");
      if (r.seen) events(root, "partial", r.seen.page);
      if (s.unclaimed.length && r.request === 0) {
        events(root, "unclaimed", s.unclaimed);
        count.unclaimed += s.unclaimed.length;
      }
      else check(!root.querySelector("[data-events=unclaimed]"), "unowned event presented as a request");
      count.partial++;
      return;
    }
    const own = e => e.request === r.request;
    const commands = e => e.version === r.version;
    const belongs = e => r.actions.includes(e.action);
    const slot = Math.floor(r.request / 2);
    const models = raw(root, "models");
    same(models.delta, s.delta.filter(own), "Delta ownership or vectors");
    same(models.gate, s.gate.filter(belongs), "gate ownership or vectors");
    same(models.transactions, s.transactions.filter(commands), "transaction evidence");
    same(models.commands, s.commands.filter(commands), "command evidence");
    same(models.attempts, s.attempts.filter(a => a.owner === r.version), "eligibility evidence");
    same(models.queries, s.queries.filter(commands), "query evidence");
    count.delta += models.delta.length;
    count.gate += models.gate.length;
    const versions = raw(root, "versions");
    same(versions.releases, s.releases.filter(e => e.slot === slot), "release order");
    same(versions.demands, s.demands.filter(commands), "visual demands");
    same(versions.boundaries, s.boundaries.filter(commands), "version boundaries");
    same(versions.versions, s.versions.filter(e => Math.abs(e.version - r.version) < 2), "adjacent versions");
    if (r.revision) {
      const change = raw(root, "revision");
      same(change.revision, r.revision, "revision evidence");
      same(change.settle_blocks, r.settle_blocks, "writer overlap");
      const old = s.rows[r.request - 1], rev = r.revision;
      const calls = s.pages.filter(e => old.actions.includes(e.action) && e.kind === "input");
      const info = get(root, "[data-interruption]");
      const values = all(info, "dl.kv dd").map(el => el.textContent);
      const en = document.documentElement.lang === "en";
      const success = old.code === "X" ? ["before_input","partial_input"].includes(rev.interruption) :
        old.code === "O" ? rev.interruption === "before_input" : null;
      check(info.dataset.interruption === rev.interruption && calls.length === rev.input_calls &&
        values[1] === String(calls.length) && rev.intercepted === success &&
        values[3] === (success === null ? "—" : success ? (en ? "Yes" : "是") : (en ? "No" : "否")),
        "different input count or interception");
      const text = {
        before_input:en ? "Blocked before any input" : "输入前阻止",
        partial_input:en ? "Partial input, blocked before Enter" : "已有输入，回车前阻止",
        wait:en ? "WAIT without interception" : "正常等待，未拦截",
        delivery_unknown:en ? "Delivery or order unknown" : "交付或先后未知"
      }[rev.interruption];
      if (text) same(values[2], text, "wrong intervention label");
    }
    if (r.request === 0) {
      const session = raw(root, "session");
      for (const name of ["supervision","phases","initialization","versions","generations","publication","demands","releases",
                           "producer_end","cost","work","offline","journal_bounds","journal_offset","journal_end"]) {
        same(session[name], s[name], `session ${name}`);
      }
      same(session.initial_delta, s.delta.filter(d => d.kind === "init"), "initial Delta");
      same(session.initial_reads, s.calls.filter(q => q.purpose === "init"), "initial reads");
      same(session.initial_draws, s.draws.filter(d => d.slot < 0), "initial drawings");
      same(session.initial_commands, s.commands.filter(c => c.purpose === "init"), "initial commands");
      same(session.events, s.events.filter(e => e.request === null), "session events");
      same(session.pages, s.pages.filter(e => e.action === null), "session page events");
      for (const name of ["capture","reader"]) {
        same(session[name + "_segments"], report.detail.segments[name][r.pair], "paired work segments");
      }
    }
    events(root, "events", s.events.filter(own));
    events(root, "pages", s.pages.filter(belongs));
    same(attr(root, "call").map(Number), r.calls, "call list");
    for (const q of s.calls.filter(own)) {
      const box = get(root, `[data-call="${q.id}"]`);
      const info = raw(box, "call");
      same(info.call, q, "read or rejection record");
      if (q.use === "aborted") {
        check(q.raw === null && !["returned","classified","read","source","frame"].some(k => k in q)
          && !q.valid && !q.strict && q.effective === null && q.effective_source === null,
          "aborted call gained a return");
        check(all(box, ".warning").some(el => el.textContent === q.error), "missing read timeout warning");
      }
      same(info.wait, s.waits.find(w => w.next_call === q.id) ?? null, "wait assignment");
      same(info.generations, s.generations.filter(g => g.call === q.id), "refresh attribution");
      same(attr(box, "risk").map(Number), s.frames.filter(f => f.call === q.id && f.category === "risk").map(f => f.seq),
        "risk entry identity");
      same(attr(box, "reject").map(Number), q.rejections.map(e => e.id), "rejection identity");
      count.calls++;
    }
    same(attr(root, "action").map(Number), r.actions, "action list");
    for (const a of s.actions.filter(own)) {
      const box = get(root, `[data-action="${a.id}"]`);
      const shown = raw(box, "action");
      same(shown.action, a, "raw action or page evidence");
      same(shown.trusted, a.fact.delivery ? s.trusted[a.fact.delivery.ordinal] : null, "trusted event identity");
      const checks = [...a.checks, a.comparison_timeout].filter(Boolean);
      same(attr(box, "check"), checks.map(c => `${a.id}:${c.check}`), "recorded and drained checks");
      for (const c of checks) {
        const view = get(box, `[data-check="${a.id}:${c.check}"]`);
        same(raw(view, "effect"), c, "Effect or Receipt vector");
        if (c.at === null) check(c.verdict === null && !!view.querySelector(".warning"), "lost timeout warning");
        const files = all(view, "img").map(img => img.getAttribute("src"));
        same(files, data.pixels && c.receipt ? [`checks/${c.receipt.gray}.png`] : [], "Receipt image");
        count.effects++;
      }
      count.actions++;
    }
    const draws = s.draws.filter(d => belongs(d) || (d.action === null && d.slot === slot));
    same(attr(root, "draw").map(Number), draws.map(d => d.id), "draw identity");
    for (const d of draws) {
      const div = get(root, `[data-draw="${d.id}"]`);
      const paint = raw(div, "draw");
      same(paint.draw, d, "paint record");
      same(paint.change, s.changed_draws.find(x => x.draw === d.id) ?? null, "coverage record");
      same(all(div, "img").map(img => img.getAttribute("src")), data.pixels ? [`images/${d.rgb}.png`] : [], "draw image");
    }
    linked(root, s, r);
  }
  async function timeline(sides) {
    if (!sides.length) return;
    check(!id("full").checked, "unexpected timeline mode");
    id("full").click();
    const times = new Set([0]);
    const state = sides.map(s => {
      const base = origin(s.rows[0]);
      times.add(s.rows[0].deadline);
      for (const stamp of expected.ticks[s.name]) times.add(stamp - base);
      return {s, base, root:panel(s.name.at(-1)), seq:0, delivery:0, publication:0,
        reads:s.calls.filter(q => q.request === 0 && q.raw),
        signals:s.frames.filter(f => present(f.output?.published_at))};
    });
    const ordered = Array.from(times).sort((a,b) => a - b);
    check(Number(id("rails").dataset.steps) === ordered.length && Number(id("clock").min) === ordered[0]
      && Number(id("clock").max) === ordered.at(-1), "whole-session timeline bounds or membership");
    range(ordered[0]);
    check(id("back").disabled, "timeline start");
    for (let n = 0; n < ordered.length; n++) {
      if (n) id("forward").click();
      check(elapsed() === ordered[n] && Number(id("clock").value) === ordered[n], "skipped or invented timestamp");
      for (const p of state) {
        const at = ordered[n] + p.base;
        while (p.seq < p.s.frames.length && p.s.frames[p.seq].end_ns <= at) p.seq++;
        check(Number(p.root.dataset.seq) === p.seq, "cursor used an incomplete or obsolete picture");
        const seen = p.delivery, sent = p.publication;
        while (p.delivery < p.reads.length && p.reads[p.delivery].exit <= at) p.delivery++;
        while (p.publication < p.signals.length && p.signals[p.publication].output.published_at <= at) p.publication++;
        if (!n || seen !== p.delivery || sent !== p.publication) {
          same(attr(get(p.root, "[data-signals]"), "frame").map(Number),
            [p.signals[p.publication - 1]?.seq, p.reads[p.delivery - 1]?.frame].filter(present),
            "signal or request read cursor");
        }
        count.cursors++;
      }
      count.steps++;
      if (n && n % 2048 === 0) await frame();
    }
    check(id("forward").disabled, "timeline end");
    key(document.body, "ArrowLeft");
    check(elapsed() === ordered.at(-2), "backward step");
    key(document.body, "ArrowRight");
    check(elapsed() === ordered.at(-1), "forward key");
    id("zero").click();
    check(elapsed() === 0, "zero control");
    const next = ordered.find(x => x > 0);
    if (next > 1) {
      range(next - 1);
      id("forward").click();
      check(elapsed() === next, "forward from between timestamps");
      id("back").click();
      check(elapsed() === 0, "back from first positive timestamp");
    }
    id("play").click();
    check(id("play").getAttribute("aria-pressed") === "true", "play did not start");
    await frame();
    await frame();
    check(elapsed() > 0, "play did not advance");
    id("zero").click();
    check(id("play").getAttribute("aria-pressed") === "false" && elapsed() === 0, "seek failed to stop play");
    id("full").click();
  }
  async function readings(s) {
    const root = panel(s.name.at(-1));
    const move = get(root, ".framebox input[type=number]");
    const reader = get(root, "[data-reader]");
    const links = get(root, "[data-links]");
    const prev = get(root, '[data-direction="previous"]');
    const next = get(root, '[data-direction="next"]');
    const seek = seq => {
      move.value = String(seq);
      key(move, "Enter");
      check(Number(root.dataset.seq) === seq && elapsed() === s.frames[seq-1].end_ns - s.rows[0].due,
        "frame number did not seek the exact capture end");
    };
    expand(reader);
    for (const f of s.frames) {
      seek(f.seq);
      check(prev.disabled === (f.seq === 1) && next.disabled === (f.seq === s.frames.length), "frame bounds");
      if (f.seq === 1 && s.frames.length > 1) {
        next.click();
        check(Number(root.dataset.seq) === 2, "next frame");
        prev.click();
        check(Number(root.dataset.seq) === 1, "previous frame");
      }
      same(raw(root, "frame"), f, "capture or encoder provenance");
      const o = f.output, e = f.entry;
      const source = o ? s.frames[o.source - 1].output : null;
      const table = get(reader, "[data-source]");
      check(table.dataset.source === String(o?.source ?? ""), "mislabelled source");
      if (source) {
        check(source.reason === "normal" && table.textContent.includes(source.grid), "different source grid");
        const scores = rows(table, "table");
        check(scores.length === 29, "missing class");
        for (let i = 0; i < scores.length; i++) {
          const cell = source.cells[i];
          same(scores[i].slice(1), [String(source.scores[i]), String(cell),
            `${(cell % 30) * 32 + 16}, ${Math.floor(cell / 30) * 32 + 16}`], "score, cell or center");
        }
        if (f.seq !== o.source) same(raw(table, "source"), source, "cached source vector");
        count.classes += scores.length;
      } else check(!table.querySelector("table"), "unencoded frame shows Reader values");
      const targets = [o?.source, o && o.entry_seq !== f.seq ? o.entry_seq : null,
        e && e.result !== f.seq ? e.result : null, e?.prior].filter(present);
      same(attr(links, "frame").map(Number), targets, "original entry, replacement or source link");
      const stamps = [e?.at, o?.worker?.start, o?.published_at].filter(present);
      same(attr(links, "at").map(Number), stamps, "missing or invented signal or forward time");
      for (let i = 0; i < stamps.length; i++) {
        all(links, "[data-at]")[i].click();
        check(elapsed() + s.rows[0].due === stamps[i], "frame event jump");
        if (Number(root.dataset.seq) !== f.seq) seek(f.seq);
        count.seeks++;
      }
      for (let i = 0; i < targets.length; i++) {
        all(links, "[data-frame]")[i].click();
        check(Number(root.dataset.seq) === targets[i], "frame provenance jump");
        if (targets[i] !== f.seq) seek(f.seq);
        count.links++;
      }
      if (data.pixels) {
        const img = get(root, ".screen img");
        check(!img.hidden && img.getAttribute("src") === `images/${f.rgb}.png`, "wrong replay image");
        if (f.seq === 1) {
          await img.decode();
          check(img.naturalWidth === 960 && img.naturalHeight === 576, "wrong local picture dimensions");
          img.click();
          check(id("zoom").open && id("large").src === img.src, "picture zoom");
          id("close").click();
          check(!id("zoom").open, "zoom did not close");
        }
      } else {
        check(!root.querySelector("img") && get(root, ".empty").textContent.includes(f.rgb), "metadata picture leak");
      }
      count.frames++;
      if (f.seq % 128 === 0) await frame();
    }
    reader.open = false;
    get(root, '[data-raw="frame"]').open = false;
    if (id("full").checked) id("full").click();
    id("zero").click();
  }
  check(data.receipt === expected.evidence && data.pixels === expected.pixels && data.synthetic === expected.synthetic,
    "wrong viewer mode");
  const passes = [];
  for (const lang of ["zh-CN", "en"]) {
    count = {lang, panels:0, filters:0, filter_cases:{}, unclaimed:0, sender_prefixes:0, sender_messages:0,
      clocks:0, events:0, calls:0, raw:0, actions:0, effects:0, delta:0,
      gate:0, partial:0, links:0, seeks:0, steps:0, cursors:0, frames:0, classes:0};
    if (document.documentElement.lang !== lang) id("language").click();
    overview(lang);
    for (const anchor of ["d", "arrival"]) {
      choose("anchor", anchor);
      for (const [p, pair] of expected.pairs.entries()) {
        choose("pair", p);
        const sides = arms.map(a => byName[pair + a]);
        const verified = sides.filter(s => s.verified);
        for (let i = 0; i < 20; i++) {
          get(id("requests"), `button[data-request="${i}"]`).click();
          check(index() === 20 * p + i && id("position").textContent.includes(`${pair} / ${sides[0].rows[i].slot}`),
            "request selector");
          check(get(id("requests"), '[aria-pressed="true"]').dataset.request === String(i), "wrong active request");
          check(id("clock").disabled === !verified.length && id("play").disabled === !verified.length
            && elapsed() === 0 && !id("full").checked, "wrong initial alignment");
          for (const s of sides) auditPanel(panel(s.name.at(-1)), s, s.rows[i]);
          if (i === 0) {
            await timeline(verified);
            if (anchor === "d") for (const s of verified) await readings(s);
          }
        }
        await frame();
      }
    }
    for (const [key, total] of Object.entries(expected.counts)) check(count[key] === total, `wrong ${key} count`);
    check(count.frames === data.bundle.sessions.reduce((sum,s) => sum + (s.verified ? s.frames.length : 0), 0),
      "frame denominator");
    passes.push(count);
  }
  choose("anchor", "d");
  const first = expected.pairs.findIndex(p => arms.some(a => byName[p + a].verified));
  choose("pair", first < 0 ? 0 : first);
  get(id("requests"), '[data-request="0"]').click();
  if (!data.pixels) check(!document.querySelector("img[src]"), "unexpected asset access");
  if (data.synthetic && data.pixels && first >= 0) {
    const img = document.querySelector(".screen img");
    check(img && !id("play").disabled, "no fixture picture");
    id("play").click();
    img.dispatchEvent(new Event("error"));
    check(id("play").disabled && id("play").getAttribute("aria-pressed") === "false"
      && id("notice").textContent.includes("failed to load"), "image failure ignored");
    id("language").click();
    check(id("play").disabled && id("notice").textContent.includes("图像读取失败"), "error lost after translation");
  }
  return passes;
}

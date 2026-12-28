(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const packet = JSON.parse($("evidence").textContent);
  const {bundle, pixels, synthetic} = packet;
  const {sessions, report} = bundle;
  const arms = ["C", "F"];
  const table = new Map(sessions.map(s => [s.name, s]));
  const pairs = Array.from(new Set(sessions.map(s => s.name.slice(0, 3))));
  const choices = pairs.flatMap(pair => Array.from({length:20}, (_, request) => {
    const sides = arms.map(arm => {
      const s = table.get(pair + arm);
      const r = s.rows[request];
      if (r.pair !== pair || r.request !== request || r.arm !== arm) throw Error("Assignment mismatch");
      return {s, r, arm};
    });
    return {pair, request, sides};
  }));
  if (choices.length !== 240 || table.size !== 24) throw Error("Incomplete replay population");

  const MS = 1000000;
  const display = {index:0, lang:0, filter:"all", anchor:"d", full:false, at:0};
  let panels = [];
  let steps = [];
  let low = 0, high = 0, playback = 0;
  let imageFailure = false;
  let selected = choices.map((_, n) => n);
  const t = (zh, en) => display.lang ? en : zh;
  const present = x => x !== null && x !== undefined;
  const yes = x => !present(x) ? "—" : x ? t("是", "Yes") : t("否", "No");
  const pad = n => String(n).padStart(2, "0");
  const diff = (end, start) => present(end) && present(start) ? end - start : null;
  const time = (ns, digits = 3) => present(ns) ? (ns / MS).toFixed(digits) : "—";
  const identity = n => present(n) ? `#${n}` : "—";
  const current = () => choices[display.index];
  const origin = r => display.anchor === "d" ? r.due : r.times.arrival;
  const pending = r => !r.side_effects_known || r.status === "unknown";
  const harmful = r => !!r.group_veto || Object.keys(r.harm).length !== 0;
  const final = r => ({text:pending(r) ? "?" : harmful(r) ? "!" : r.T_a && r.T_d ? "✓" : r.Y ? "◷" : "·",
    color:pending(r) ? "unknown" : harmful(r) ? "bad" : r.T_a && r.T_d ? "ok" : "neutral"});
  const translated = (dict, key) => !present(key) ? "—" : dict[key] ? t(...dict[key]) : key;
  const status = {
    not_launched:["未启动","Not launched"], not_arrived:["未到达","Not received"],
    initialization_failed:["初始化失败","Initialization failed"], setup_failed:["布置失败","Setup failed"],
    missing_session:["会话记录缺失","Missing session"], unstarted:["未取得写入权","No writer turn"],
    withdrawn:["已撤销","Withdrawn"], blocked:["输入已拦截","Input blocked"],
    in_flight:["在途写入","Write in flight"], unresolved:["无法定位","Unresolved target"],
    not_dispatched:["未派发","No dispatch"], wrong:["错误或未完成","Wrong or incomplete"],
    unknown:["未知","Unknown"], correct:["正确完成","Correct"], harm:["伤害或整组否决","Harm or group veto"],
    timeout:["超时","Timed out"]
  };
  const use = {available:["返回可用","Available"], init:["初始化","Initialization"], aborted:["中止","Aborted"],
    discard:["迟到丢弃","Late discard"], cleanup:["仅在途清理","Cleanup only"]};
  const interruption = {
    before_input:["输入前阻止","Blocked before any input"],
    partial_input:["已有输入，回车前阻止","Partial input, blocked before Enter"],
    wait:["正常等待，未拦截","WAIT without interception"],
    no_block:["无拦截证据","No evidence of interception"],
    other_stop:["其他停止原因","Other stop"],
    setup_failed:["布置失败","Setup failed"],
    delivered:["有效期内交付","Delivered within authority"],
    expired_delivery:["越界交付","Delivery outside authority"],
    delivery_unknown:["交付或先后未知","Delivery or order unknown"],
    unsafe:["有害或顺序不明","Harm or uncertain order"]
  };
  const kinds = {open:["打开","Open"], page:["翻页","Flip"], save:["保存","Save"], navigate:["导航","Navigate"]};
  const commands = [
    ["空闲","Idle"], ["记为工作窗口","Remember work"], ["记为备用窗口","Remember alternate"],
    ["改去工作窗口","Switch to work"], ["改去备用窗口","Switch to alternate"], ["暂停","Pause"], ["继续","Resume"]
  ];
  const stages = {
    setup_start:["开始布置","Setup starts"], setup_ack:["布置绘制确认","Setup paint ack"],
    setup_end:["布置结束","Setup ends"], d:["计划到达","Scheduled"], wake:["发令唤醒","Sender wakes"],
    arrival:["实际入队","Enqueued"], notify:["开始通知","Notify starts"], notify_end:["通知返回","Notify ends"],
    receive:["循环收取","Loop receives"], register_start:["开始登记","Registration starts"],
    submit:["提交版本","Version submitted"], registered:["登记生效","Version registered"],
    register_end:["登记返回","Registration returns"], wait_end:["独占等待结束","Writer wait ends"],
    work:["取得写入权","Writer acquired"], read_entry:["初读进入","Initial read starts"],
    first_capture:["首张合格图返回","First qualifying capture"], first_signal:["首个合格真实发布","First qualifying signal"],
    read:["初读有效返回","Usable initial read"], proposal:["首提议","First proposal"], ready:["定位就绪","Ready to locate"],
    issue:["首派发","First dispatch"], sent:["首派发返回","First dispatch returns"],
    open_issue:["首次打开派发","First open dispatch"], open_sent:["首次打开返回","First open returns"],
    first_accept_raw:["首次原接受","First raw acceptance"], accept_raw:["原接受","Raw acceptance"],
    accept:["有效接受","Live acceptance"], mutation:["实际访问或写入","Visit or write"],
    first_apply:["首次应用返回","First application returns"], apply:["末次应用返回","Last application returns"],
    comparison_start:["比较开始","Comparison starts"], comparison_end:["比较返回","Comparison returns"],
    comparison_drained:["超时后比较排空","Comparison drained after timeout"],
    consumer_start:["开始消费","Consumer starts"], validation:["第一次验证","First validation"],
    gate_start:["门控开始","Gate starts"], gate_end:["门控返回","Gate returns"],
    candidate_ready:["候选已算出","Candidate computed"], candidate_end:["候选线程结束","Candidate worker ends"],
    revalidation:["第二次验证","Second validation"], commit:["实际提交","Commit"],
    consumer_end:["消费返回","Consumer returns"], query_end:["导航查询结束","Query ends"],
    handled:["处理结束","Handler ends"], settle_start:["开始排空","Settle starts"], settle_end:["排空结束","Settle ends"],
    release:["写入权交接","Writer released"], evidence_end:["联合证据终点","Evidence endpoint"],
    completion:["正确完成","Correct completion"], close:["槽关闭","Slot closes"], until:["有效期右界","Authority boundary"],
    actual_until:["入队或关闭边界","Arrival or close"], planned_until:["计划边界","Planned boundary"],
    invalidated:["版本失效","Invalidation"], first_denial:["首次拒绝","First denial"], blocked:["首次阻止执行","First block"]
  };
  const filters = [
    ["all", "全部配对", "All pairs", () => true],
    ["failed", "至少一臂未完成", "Any incomplete", x => x.sides.some(v => !v.r.Y)],
    ["late", "正确但超出时限", "Correct but late", x => x.sides.some(v => v.r.Y && (!v.r.T_a || !v.r.T_d))],
    ["missing", "缺证或缺终点", "Missing evidence or endpoint",
      x => x.sides.some(({s,r}) => !s.verified || !present(r.times.arrival) || !present(r.times.issue)
        || !present(r.times.accept) || !present(r.times.completion))],
    ["unknown", "副作用未知", "Unknown effects", x => x.sides.some(v => pending(v.r))],
    ["harm", "伤害或整组否决", "Harm or group veto", x => x.sides.some(v => harmful(v.r))],
    ["difference", "两臂计分不同", "Score differs", x => ["Y", "T_a", "T_d", "first30_a", "first30_d"]
      .some(key => x.sides[0].r[key] !== x.sides[1].r[key])],
    ["eligible", "有同帧资格", "Eligible frame", x => x.sides.some(v => v.r.eligible > 0)],
    ["forced", "已做同帧前向", "Forced frame", x => x.sides.some(v => v.r.forced > 0)],
    ["reject", "有缓存拒读", "Cache rejected", x => x.sides.some(({s,r}) => s.verified
      && r.calls.some(id => s.calls[id].rejections.length))],
    ["gap", "检查缺少变图发布", "Changed frame not published", x => x.sides.some(({s,r}) => s.verified
      && r.calls.some(id => s.calls[id].purpose === "verify" && s.calls[id].gap))],
    ["uncovered", "绘制缺少截图覆盖", "Paint without a capture", x => x.sides.some(({s,r}) => s.verified
      && s.changed_draws.some(d => r.actions.includes(d.action) && d.frames.length === 0))],
    ["wait", "有 wait", "Recorded wait", x => x.sides.some(({s,r}) => s.verified
      && s.waits.some(w => w.request === r.request))],
    ["revisions", "改令 X/U/O/V", "Revisions X/U/O/V", x => "XUOV".includes(x.sides[0].r.code)],
    ["cleanup", "丢弃或清理", "Discard or cleanup", x => x.sides.some(({s,r}) => s.verified
      && r.calls.some(id => ["discard", "cleanup"].includes(s.calls[id].use)))],
    ["timeout", "超时", "Timeout", x => x.sides.some(({s,r}) => r.status === "timeout"
      || (s.verified && r.actions.some(k => s.actions[k].timed_out)))],
    ["partial", "未通过审核", "Unverified", x => x.sides.some(v => !v.s.verified)]
  ];
  const matches = test => choices.flatMap((x, n) => test(x) ? [n] : []);
  const indexed = filters.map(([key, zh, en, test]) => ({key, names:[zh, en], ids:matches(test)}));

  function node(tag, text, cls) {
    const el = document.createElement(tag);
    if (present(text)) el.textContent = String(text);
    if (cls) el.className = cls;
    return el;
  }
  function add(parent, tag, text, cls) {
    const el = node(tag, text, cls);
    parent.append(el);
    return el;
  }
  function title(el, text) {
    el.setAttribute("aria-label", text);
    el.title = text;
    return el;
  }
  function button(parent, text, callback, cls = "jump") {
    const el = add(parent, "button", text, cls);
    el.type = "button";
    el.addEventListener("click", callback);
    return el;
  }
  function options(el, items, value) {
    el.replaceChildren(...items.map(([val, label]) => {
      const item = node("option", label);
      item.value = String(val);
      return item;
    }));
    el.value = String(value);
  }
  function details(parent, name, open = false) {
    const el = add(parent, "details");
    el.open = open;
    add(el, "summary", name);
    return el;
  }
  function raw(parent, label, value, key) {
    const el = details(parent, label);
    el.dataset.raw = key;
    const pre = add(el, "pre");
    el.addEventListener("toggle", () => {
      if (el.open && !pre.textContent) pre.textContent = JSON.stringify(value, null, 2);
    });
    return el;
  }
  function grid(parent, headers, list) {
    const el = add(add(parent, "div", null, "scroll"), "table");
    const row = add(add(el, "thead"), "tr");
    for (const text of headers) add(row, "th", text).scope = "col";
    const body = add(el, "tbody");
    for (const fields of list) {
      const tr = add(body, "tr");
      for (const field of fields) {
        const cell = add(tr, "td");
        if (field instanceof Node) cell.append(field);
        else cell.textContent = present(field) ? String(field) : "—";
      }
    }
    return el;
  }
  function facts(parent, fields) {
    const el = add(parent, "dl", null, "kv");
    for (const [name, value] of fields) {
      add(el, "dt", name);
      add(el, "dd", value ?? "—");
    }
  }
  function eventValue(r, stamp) {
    if (!present(stamp)) return "—";
    const delta = diff(stamp, origin(r));
    return present(delta) ? `${time(delta)} ms` : `${time(stamp)} ms · T0`;
  }
  function jump(parent, v, at, label) {
    if (!present(at)) return add(parent, "span", label ? `${label} —` : "—", "subtle");
    const el = button(parent, label ?? eventValue(v.r, at), () => seek(v, at));
    el.dataset.at = String(at);
    el.disabled = !v.s.verified || !present(origin(v.r));
    return title(el, `T0 ${at} ns · ${display.anchor} ${diff(at, origin(v.r)) ?? "—"} ns`);
  }
  function frameLink(parent, v, seq, label) {
    const id = label ? `${label} ${identity(seq)}` : identity(seq);
    if (!present(seq)) return add(parent, "span", id, "subtle");
    const el = button(parent, id, () => showFrame(v, seq));
    el.dataset.frame = String(seq);
    el.disabled = !present(origin(v.r));
    return title(el, `${t("跳到完整帧","Jump to frame")} #${seq}`);
  }
  function image(parent, file, caption, lazy = false) {
    const img = add(parent, "img");
    if (lazy) img.loading = "lazy";
    img.alt = caption;
    img.tabIndex = 0;
    img.setAttribute("role", "button");
    img.onerror = imageError;
    const zoom = () => {
      stop();
      $("large").src = img.src;
      $("large").alt = img.alt;
      $("caption").textContent = img.alt;
      $("zoom").showModal();
    };
    img.onclick = zoom;
    img.onkeydown = e => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        zoom();
      }
    };
    if (file) img.src = file;
    return img;
  }
  function imageError() {
    imageFailure = true;
    stop();
    $("play").disabled = true;
    notice();
  }
  function notice() {
    const note = [];
    if (synthetic) note.push(t("人工事件表，仅核查工具。没有在线成绩。","Artificial fixture for tool checks. No online results."));
    if (!report.gates.complete) note.push(t("有会话未通过审核。缺证的位置不计完成。","Some sessions lack verified evidence. These positions receive no completion credit."));
    if (!report.gates.supervision) note.push(t("完整监督未获证明。","Complete supervision is unproven."));
    if (imageFailure) note.push(t("本地图像读取失败。已停止自动播放。","A local image failed to load. Automatic playback is disabled."));
    $("notice").hidden = !note.length;
    $("notice").textContent = note.join(" ");
  }
  function distributions(parent) {
    const box = details(parent, t("全量完成与分段时延 · 毫秒", "Completion and stage latencies · ms"));
    box.dataset.distributions = "both";
    add(box, "p", t(
      "全量分位数按每臂 240 项取第 120 和 228 项。分段表按各自实测终点插值；差值只取同一请求两侧都有终点的配对。",
      "Full-population ranks use positions 120 and 228 of 240. Stage quantiles interpolate observed endpoints; differences use only requests observed in both arms."
    ), "subtle");
    const full = ns => present(ns) ? time(ns) : t("未达到","Not reached");
    for (const [key, code, zh, en] of [["arrival","a","实际入队","Arrival"],["d","d","计划时刻","Schedule"]]) {
      add(box, "h3", `${code} · ${t(zh,en)}`, "spaced");
      const totals = grid(box, [t("臂","Arm"), t("正确终点","Endpoints"), "<30 ms", t("限时正确","On time"), "P50", "P95"],
        arms.map(arm => {
          const c = report.arms[arm].completion[code];
          return [arm, `${c.available.observed}/${c.planned}`, c.curve["30"], c.service, full(c.full_p50), full(c.full_p95)];
        }));
      totals.dataset.completion = key;
      const stageRows = [];
      const clocks = report.clocks[key];
      const cell = v => `${v.observed} · ${time(v.p50)} / ${time(v.p95)}`;
      for (const name of ["registered","first_capture","first_signal","read","proposal","issue","open_issue",
                          "open_sent","accept","apply","comparison_end","commit","release","completion"]) {
        const group = clocks[name];
        stageRows.push([translated(stages,name), cell(group.C), cell(group.F), cell(group.delta)]);
      }
      const columns = ["C", "F", "F − C"].map(title => `${title} · n · P50 / P95`);
      grid(box, [t("阶段","Stage"), ...columns], stageRows).dataset.latencies = key;
    }
  }
  function overview() {
    document.documentElement.lang = t("zh-CN", "en");
    document.title = `OpenSkydive · force01 · ${t("配对回放", "Paired replay")}`;
    $("language").textContent = t("English", "简体中文");
    $("headline").textContent = t("等待核验时，提前算这一帧有用吗？","Does a same-frame forward help after a wait?");
    $("intro").textContent = t(
      "C 沿用原缓存决定。F 仅在同一调用仍有效、原会复用过旧来源时，对该帧做一次真实前向。按预排位置配对，未完成、撤销和缺测都保留。",
      "C keeps the cache decision. F runs one forward on the same frame if the waiting call still has authority and would reuse a stale source. Every planned position stays paired, including cancellations and missing evidence."
    );
    notice();
    const totals = $("totals");
    totals.replaceChildren();
    for (const [key, name] of [
      ["Y", t("正确完成", "Correct")], ["T_a", t("按实际入队限时正确", "On time from arrival")],
      ["T_d", t("按计划时刻限时正确", "On time from schedule")],
      ["first30_a", t("最终正确、入队至首派发 <30 ms", "Correct, first dispatch <30 ms from arrival")]
    ]) {
      const counts = report.cells[key];
      const card = add(totals, "div", null, "card");
      card.dataset.metric = key;
      add(card, "small", name);
      const line = add(card, "strong", null, "flex");
      for (const arm of arms) add(line, "span", `${arm} ${counts[arm]}/${counts.n}`, arm.toLowerCase());
      add(card, "small", `F − C   ${counts.net > 0 ? "+" : ""}${counts.net} · ${t("仅 C","C only")} ${counts.C_only} · ${t("仅 F","F only")} ${counts.F_only}`);
    }
    $("navigator").textContent = t("按请求对照","Compare a request");
    $("pairLabel").textContent = t("会话对","Pair");
    $("filterLabel").textContent = t("跳转条件","Jump filter");
    $("previous").textContent = t("← 上一个","← Previous");
    $("next").textContent = t("下一个 →","Next →");
    options($("pair"), pairs.map((id, n) => {
      const r = table.get(id + "C").rows[0];
      return [n, `${id} · ${t("轮","wave")} ${r.wave} · ${t("布局","layout")} ${r.layout} · ${r.position ? "FC" : "CF"}`];
    }), Math.floor(display.index / 20));
    options($("filter"), indexed.map(o => [o.key, `${t(...o.names)} (${o.ids.length})`]), display.filter);
    $("keys").textContent = t(
      "每格上方为原请求编号和类型，下方依次为 C、F。✓ 两时钟达标　◷ 正确但至少一时钟未达标　· 未完成　! 伤害或整组否决　? 副作用未知。跳转条件只控制上一个和下一个。",
      "Request index and code above C then F. ✓ on time on both clocks · ◷ correct but late on at least one clock · · incomplete · ! harm or group veto · ? unknown effects. The filter controls Previous and Next only."
    );
    $("timeline").textContent = t("对齐两臂的经过时间","Align elapsed time");
    $("anchorLabel").textContent = t("起点","Origin");
    options($("anchor"), [["d",t("计划时刻 d","Scheduled d")], ["arrival",t("实际入队 a","Arrival a")]], display.anchor);
    $("fullLabel").textContent = t("整个会话","Whole session");
    title($("back"), t("上一时刻","Previous timestamp"));
    title($("forward"), t("下一时刻","Next timestamp"));
    title($("zero"), t("回到起点","Return to origin"));
    title($("clock"), t("相对时间，纳秒","Relative time in ns"));
    title($("close"), t("关闭图像","Close image"));
    $("legend").replaceChildren();
    for (const [name, zh, en] of [
      ["capture","完整截图区间","Capture"], ["forward","Reader 前向","Reader"], ["force","同帧强制","Forced"],
      ["input","派发","Dispatch"], ["judge","核验与比较","Check or comparison"],
      ["drain","排空","Settle"], ["limit","服务时限","Deadline"], ["expiry","有效期右界","Authority boundary"]
    ]) {
      const el = add($("legend"), "span");
      add(el, "i", null, name);
      el.append(t(zh, en));
    }
    $("timeNote").textContent = t(
      "黑线为共同光标。画面取各臂截至光标最后完整返回的截图，可能早于请求。来源和判分显示事后核对结果。缺少实际入队时该臂不做时钟对齐。← / → 逐时刻，P / N 逐请求。",
      "The black cursor selects each arm’s latest completed capture, which can predate the request. Provenance and scores are retrospective. Arms without a measured arrival stay unaligned on that clock. ← / → step through timestamps; P / N move between requests."
    );
    const summary = $("summary");
    summary.replaceChildren();
    add(summary, "h2", t("全量判据和成本","Full-population decision and costs"));
    const pass = !synthetic && report.eligible_for_review;
    summary.dataset.decision = synthetic ? "fixture" : pass ? "review" : "retain";
    add(summary, "p", synthetic ? t("本页为人工夹具。","This page contains an artificial fixture.")
      : pass ? t("满足扩大对照的讨论条件。默认策略保持不变。","Eligible for review of a wider comparison. Defaults are unchanged.")
      : t("未通过全部判据。保留原策略。","Some requirements failed. Retain the original policy."), pass ? "ok spaced" : "warning");
    add(summary, "p", `${t("未通过","Failed")} (${report.failed.length}): ${report.failed.join(" · ") || "—"}`, "subtle");
    if (report.costs) {
      const units = k => ["cpu","lifetime_cpu"].includes(k) ? `${k} · ns` : k;
      grid(summary, [t("各臂合计","Arm totals"), "C", "F", "F − C"], Object.keys(report.costs.C).map(k =>
        [units(k), report.costs.C[k], report.costs.F[k], report.costs.F[k] - report.costs.C[k]])).dataset.costs = "all";
    } else add(summary, "p", t("证据不足，未比较总成本。","Insufficient evidence for aggregate costs."), "subtle spaced");
    const matrix = report.harm_pairs.C_by_F;
    const labels = {harm:t("有害","harm"), clear:t("无害","clear"), unknown:t("未知","unknown")};
    grid(summary, ["C × F", ...Object.values(labels).map(label => `F · ${label}`)],
      Object.keys(labels).map(k => [`C · ${labels[k]}`, matrix[k].harm, matrix[k].clear, matrix[k].unknown])).dataset.safety = "C_by_F";
    add(summary, "p", t("九格按请求配对。任一臂未知时，不能把该对计入双方无害。","Each request pair occupies one cell. Unknown evidence on either arm excludes the pair from clear/clear."), "subtle");
    add(summary, "h3", t("改令前的输入与交付","Input and delivery at replacement"));
    grid(summary, [t("改令","Pair"), t("预排","Planned"), t("已审核","Verified"), t("未审核","Unverified"),
      t("零输入拦截","Blocked before input"), t("部分输入后拦截","Blocked after partial input"),
      "WAIT", t("交付未知","Unknown delivery"), t("按方案拦截成功","Interceptions")],
      arms.flatMap(arm => ["U","V"].map(code => {
        const group = report.detail.arms[arm].revisions[code];
        const n = group.interruption;
        return [`${arm} · ${code === "U" ? "X → U" : "O → V"}`, group.planned, group.observed, group.missing,
          group.before_input, n.partial_input ?? 0, n.wait ?? 0, n.delivery_unknown ?? 0, group.intercepted];
      }))).dataset.replacements = "all";
    add(summary, "p", t("X 须在回车交付前拦截，O 须在首次输入前拦截。正常等待、未审核和交付先后未知均不记成功。撤销不给完成分。",
      "X requires a block before Enter delivery; O requires a block before any input. WAIT, unverified cases and uncertain delivery do not count. Cancellation earns no completion credit."), "subtle");
    distributions(summary);
    raw(summary, t("配对、分层、敏感性、时钟与否决项","Pairs, strata, sensitivity, clocks and vetoes"), report, "report");
    raw(summary, t("协议与文件摘要","Protocol and file identities"),
      {revision:bundle.revision, protocol:bundle.protocol, addendum:bundle.addendum,
        documents:bundle.documents, model_bundle:bundle.model_bundle, evidence:packet.receipt}, "pins");
    $("credits").textContent = `${pixels ? t("本机私有图像","Private local images") : t("仅公开字段，不含图像","Disclosed fields only, without images")} · ${t("原始时间以各会话 T0 为零点，单位 ns。page_ms 属于独立页面时钟。","Raw host times are ns from each session’s T0. page_ms is a separate page clock.")} · SHA-256 ${packet.receipt}`;
  }

  function navigation() {
    const x = current();
    const r = x.sides[0].r;
    const offset = Math.floor(display.index / 20) * 20;
    $("pair").value = String(offset / 20);
    $("requests").replaceChildren();
    for (let n = offset; n < offset + 20; n++) {
      const item = choices[n];
      const b = button($("requests"), null, () => select(n), "request");
      b.dataset.request = String(item.request);
      b.setAttribute("aria-pressed", String(n === display.index));
      const first = item.sides[0].r;
      add(b, "span", `${pad(item.request)} ${first.code}`);
      const desc = [first.pair, first.slot, `r${item.request}`, first.code];
      for (const side of item.sides) {
        const flag = final(side.r);
        add(b, "i", flag.text, flag.color);
        desc.push(`${side.arm} ${translated(status,side.r.status)} ${flag.text}`);
      }
      title(b, desc.join(" · "));
    }
    const rank = selected.indexOf(display.index);
    $("position").dataset.index = String(display.index);
    $("position").dataset.matches = selected.join(",");
    const desc = [
      `${x.pair} / ${r.slot} / r${pad(x.request)} · ${r.code}`, `${translated(kinds, r.operation)} ${r.target}`,
      r.expected_commands.map(n => t(...commands[n])).join(" → "),
      r.expected_text || (r.page_change ? t("计划翻页","Planned flip") : t("计划同页","Planned direct")),
      `d = ${time(r.due, 0)} ms`, `L < ${time(r.deadline, 0)} ms`,
      `${t("命中","Match")} ${rank >= 0 ? rank + 1 : "—"}/${selected.length}`
    ];
    $("position").textContent = desc.join("  ·  ");
    $("previous").disabled = $("next").disabled = !selected.length;
  }

  function sourcePanel(v) {
    const root = add(v.el, "div", null, "framebox");
    const tools = add(root, "div", null, "spread");
    add(tools, "h3", t("完整截图","Completed capture"));
    const actions = add(tools, "div", null, "flex");
    v.prev = title(button(actions, "−1", () => showFrame(v, v.seq - 1), "smallbtn"), t("上一帧","Previous frame"));
    v.prev.dataset.direction = "previous";
    v.number = add(actions, "input");
    v.number.type = "number";
    v.number.min = "1";
    v.number.max = String(v.s.frames.length);
    v.number.step = "1";
    title(v.number, t("会话帧号","Session frame number"));
    const goto = () => {
      if (v.number.value && v.number.reportValidity()) showFrame(v, v.number.valueAsNumber);
    };
    v.number.onkeydown = e => { if (e.key === "Enter") goto(); };
    v.go = button(actions, t("跳帧","Go"), goto, "smallbtn");
    v.next = title(button(actions, "+1", () => showFrame(v, v.seq + 1), "smallbtn"), t("下一帧","Next frame"));
    v.next.dataset.direction = "next";
    v.screen = add(root, "div", null, "screen");
    v.empty = add(v.screen, "span", null, "empty");
    if (pixels) {
      v.img = image(v.screen, null, "");
      v.img.hidden = true;
    }
    v.overlay = add(v.screen, "div", null, "overlay");
    v.signal = add(root, "div", null, "jumps");
    v.signal.dataset.signals = v.arm;
    v.info = add(root, "div", null, "tagline");
    v.links = add(root, "div", null, "jumps");
    v.links.dataset.links = v.arm;
    v.reader = details(root, t("Reader 原始分数、格位与真实来源","Reader scores, cells and real source"));
    v.reader.dataset.reader = v.arm;
    v.readerBody = add(v.reader, "div");
    v.reader.addEventListener("toggle", () => { if (v.reader.open) reader(v); });
    v.rawFrame = details(root, t("该帧入口、资格、工作线程和发布记录","Frame entry, eligibility, worker and publication"));
    v.rawFrame.dataset.raw = "frame";
    v.frameData = add(v.rawFrame, "pre");
    v.rawFrame.addEventListener("toggle", () => { if (v.rawFrame.open) frameRecord(v); });
  }
  const itemAt = (s, seq) => present(seq) ? s.frames[seq - 1] : null;
  function reader(v) {
    const frame = itemAt(v.s, v.seq);
    const seq = frame?.output?.source;
    const source = itemAt(v.s, seq)?.output;
    v.readerBody.replaceChildren();
    v.readerBody.dataset.source = seq ?? "";
    if (!source) {
      add(v.readerBody, "p", t("该帧没有编码结果。","This frame has no encoded output."), "subtle");
      return;
    }
    const classes = [..."ABCDEFGHIJKL>"].map(c => `${t("按钮","Button")} ${c}`)
      .concat([..."ABCDEFGHIJKL"].map(c => `${t("前台","Foreground")} ${c}`), ["ready", "busy", "refused", "saved"]);
    const rows = source.scores.map((p, i) => {
      const cell = source.cells[i];
      return [`${i} · ${classes[i]}`, String(p), cell, `${32 * (cell % 30) + 16}, ${32 * Math.floor(cell / 30) + 16}`];
    });
    add(v.readerBody, "p", `${t("真实来源","Real source")} #${seq} · ${t("完整网格摘要","Full grid digest")} ${source.grid}`, "subtle");
    grid(v.readerBody, [t("类别","Class"), t("分数","Score"), t("格位","Cell"), t("中心","Center")], rows);
    if (frame.seq !== seq) {
      add(v.readerBody, "p", t("这次复用了来源帧的结果。","Scores were reused from the source frame."), "subtle");
      raw(v.readerBody, t("来源帧的完整输出","Source frame output"), source, "source");
    }
  }
  function frameRecord(v) {
    v.frameData.textContent = JSON.stringify(itemAt(v.s, v.seq) ?? null, null, 2);
  }
  function lastAt(list, at, field) {
    let a = 0, b = list.length;
    while (a < b) {
      const m = Math.floor((a + b) / 2);
      if (field(list[m]) <= at) a = m + 1;
      else b = m;
    }
    return a ? list[a - 1] : null;
  }
  function updateFrame(v, forced) {
    if (!v.s.verified) return;
    const measured = present(origin(v.r));
    const at = measured ? origin(v.r) + display.at : null;
    const frame = forced || (measured ? lastAt(v.s.frames, at, f => f.end_ns) : null);
    const seq = frame?.seq ?? 0;
    const published = measured ? lastAt(v.signals, at, f => f.output.published_at) : null;
    const read = measured ? lastAt(v.returns, at, q => q.exit) : null;
    if (v.lastSignal !== published || v.lastRead !== read) {
      v.lastSignal = published;
      v.lastRead = read;
      v.signal.replaceChildren();
      frameLink(v.signal, v, published?.seq, t("最近发布","Latest signal"));
      frameLink(v.signal, v, read?.frame, t("本请求最近返回","Last return for request"));
      if (read) add(v.signal, "span", `${t("用途","Use")}: ${translated(use, read.use)}`, "subtle");
    }
    if (seq === v.seq) {
      const value = seq ? String(seq) : "";
      if (document.activeElement !== v.number && v.number.value !== value) v.number.value = value;
      return;
    }
    v.seq = seq;
    v.el.dataset.seq = String(seq);
    v.prev.disabled = seq < 2;
    v.next.disabled = !measured || seq >= v.s.frames.length;
    v.number.disabled = v.go.disabled = !measured || !v.s.frames.length;
    v.number.value = seq ? String(seq) : "";
    v.overlay.hidden = !frame;
    v.empty.hidden = pixels && !!frame;
    if (pixels) {
      v.img.hidden = !frame;
      if (frame) {
        v.img.alt = `${v.s.name} · ${t("截图","Capture")} #${seq} · ${frame.rgb}`;
        v.img.src = `images/${frame.rgb}.png`;
      } else v.img.removeAttribute("src");
    }
    v.links.replaceChildren();
    if (frame) {
      const o = frame.output, e = frame.entry;
      v.empty.textContent = `${t("无图像版 · RGB 摘要","Metadata only · RGB digest")} ${frame.rgb}`;
      v.overlay.textContent = `#${seq} / ${v.s.frames.length} · ${eventValue(v.r, frame.start_ns)} → ${eventValue(v.r, frame.end_ns)}`;
      const tags = [frame.category ?? t("无编码入口","No entry"), frame.forced ? t("已强制","Forced") :
        frame.eligible ? t("仅影子资格","Shadow eligible") : t("无资格","Ineligible"),
        frame.actual_cache ? t("缓存","Cache") : frame.real ? t("真实前向","Real forward") : t("未编码","Unencoded"),
        frame.published ? t("有发布","Published") : t("无发布","Unpublished"),
        `${t("调用","Call")} ${identity(frame.call)}`, `${t("实读调用","Read by")} ${identity(frame.source_read)}`,
        `${t("拒读调用","Rejected by")} ${identity(frame.rejected)}`];
      v.info.textContent = tags.join(" · ");
      frameLink(v.links, v, o?.source, t("真实来源","Real source"));
      if (o && o.entry_seq !== seq) frameLink(v.links, v, o.entry_seq, t("原始入口","Original entry"));
      if (e) {
        jump(v.links, v, e.at, t("入口","Entry"));
        if (e.result !== seq) frameLink(v.links, v, e.result, t("实际编码","Encoded instead"));
        if (present(e.prior)) frameLink(v.links, v, e.prior, t("前一真实发布","Prior real"));
      }
      if (o?.worker) jump(v.links, v, o.worker.start, t("前向开始","Forward starts"));
      if (present(o?.published_at)) jump(v.links, v, o.published_at, t("发布时刻","Signal time"));
    } else {
      v.empty.textContent = measured ? t("光标前尚无完整截图。","No complete capture at this time.")
        : t("缺少实际到达，无法对齐。","No actual arrival for alignment.");
      v.info.textContent = "";
    }
    if (v.reader.open) reader(v);
    if (v.rawFrame.open) frameRecord(v);
  }

  function clocks(v) {
    const {r} = v;
    const box = details(v.el, t("每一段时间 · 毫秒","Stage clocks · ms"));
    box.dataset.clocks = v.arm;
    add(box, "p", t("首列时间相对于 T0。点击跳转；悬停查看纳秒。— 表示无此终点。","The first time column is relative to T0. Click to seek; hover for ns. — indicates no endpoint."), "subtle");
    const entries = Object.keys(stages).map(k => {
      const stamp = r.times[k];
      const name = node("span", translated(stages, k));
      name.title = k;
      const el = node("span");
      jump(el, v, stamp, present(stamp) ? time(stamp) : null);
      el.dataset.stage = k;
      return [name, el, time(diff(stamp, r.due)), time(diff(stamp, r.times.arrival))];
    });
    grid(box, [t("阶段","Stage"), "T0", "d", "a"], entries);
    if (r.revision) {
      const rev = r.revision;
      const el = add(v.el, "div", null, "log");
      el.dataset.interruption = rev.interruption;
      const bar = add(el, "div", null, "spread");
      add(bar, "strong", `r${pad(rev.prior)} → r${pad(r.request)} · ${rev.stage}`);
      button(bar, t("查看前一请求","View previous request"), () => select(display.index - 1));
      facts(el, [
        [t("前一请求已完成","Previous request complete"),yes(rev.already_complete)],
        [t("实际输入调用数","Input calls"),rev.input_calls],
        [t("前一请求的结局","Previous input outcome"),translated(interruption,rev.interruption)],
        [t("按改令标准拦截成功","Interception under the protocol"),yes(rev.intercepted)],
        [t("在途写入","Write in flight"),yes(rev.in_flight)],
        [t("比较中 / 消费中","Comparing / consuming"),`${yes(rev.comparison_active)} / ${yes(rev.consumer_active)}`],
        [t("写入者等待 / 与排空重叠","Writer wait / settle overlap"),
          `${time(r.writer_wait)} / ${time(r.settle_blocks.reduce((sum, pair) => sum + pair[1], 0))} ms`]
      ]);
      const links = add(el, "div", null, "jumps");
      for (const [key, name] of [
        ["invalidated",t("旧版本失效","Invalidation")], ["blocked", t("首次阻止","First block")],
        ["handled",t("旧处理结束","Handler ends")], ["settled",t("旧排空结束","Settled")],
        ["released",t("交接","Handoff")]
      ]) jump(links, v, rev[key], name);
      raw(el, t("改令和交接依据","Revision and handoff evidence"), {revision:rev, settle_blocks:r.settle_blocks}, "revision");
    }
    if (r.request % 2 === 0) {
      const bar = add(v.el, "div", null, "jumps");
      button(bar, `r${pad(r.request)} → r${pad(r.request+1)} · ${t("查看同槽后继请求","See successor in slot")}`, () => select(display.index + 1));
    } else if (!r.revision) {
      button(v.el, t("查看同槽前一请求","See previous request in slot"), () => select(display.index - 1));
    }
  }

  function calls(v) {
    const {s, r} = v;
    const box = details(v.el, `${t("读取、等待与拒读","Reads, waits and rejections")} · ${r.calls.length}`);
    box.dataset.calls = String(r.calls.length);
    if (!r.calls.length) add(box, "p", t("没有外层读取。","No outer read."), "subtle");
    for (const id of r.calls) {
      const q = s.calls[id];
      const el = add(box, "div", null, "log");
      el.dataset.call = String(id);
      const top = add(el, "div", null, "spread");
      add(top, "b", `#${id} · ${q.purpose} · v${q.version} · ${translated(use,q.use)}`);
      add(top, "small", `${time(q.exit - q.start)} ms`);
      const line = add(el, "div", null, "jumps");
      jump(line, v, q.start, t("进入","Entry"));
      jump(line, v, q.exit, q.error ? t("中止","Abort") : t("返回","Return"));
      frameLink(line, v, q.first, t("首张合格图","First eligible"));
      frameLink(line, v, q.first_after, t("进入后首张","First after entry"));
      frameLink(line, v, q.first_real, t("首个真实发布","First real signal"));
      frameLink(line, v, q.frame, t("送达帧","Delivered"));
      frameLink(line, v, q.source, t("真实来源","Real source"));
      add(el, "p", `min_seq ${q.minimum} · ${t("有效","Usable")} ${yes(q.valid)} · ${t("严格同帧","Strict same-frame")} ${yes(q.strict)} · ${t("合格变图 / 有效发布","Changes / eligible signals")} ${q.changes.length} / ${q.published_changes.length}`, "subtle");
      for (const frame of s.frames) {
        if (frame.call !== id || frame.category !== "risk") continue;
        const entry = frame.entry;
        const row = add(el, "div", null, "jumps");
        row.dataset.risk = String(frame.seq);
        frameLink(row, v, frame.seq, "E/risk");
        jump(row, v, entry.at);
        const reasons = (entry.handoff ?? entry.reuse).blocked;
        add(row, "span", frame.forced ? t("强制前向","Forced") :
          frame.eligible ? t("仅影子资格","Shadow eligible") : reasons.join(" · "), frame.eligible ? "ok" : "neutral");
        if (entry.result !== frame.seq) frameLink(row, v, entry.result, t("替换帧","Replacement"));
      }
      if (q.gap) add(el, "p", t("有变图，没有符合条件的真实发布。","Changed frames without a qualifying real signal."), "warning");
      if (q.error) add(el, "p", q.error, "warning");
      for (const rejection of q.rejections) {
        const row = add(el, "div", null, "jumps");
        row.dataset.reject = String(rejection.id);
        add(row, "span", `${t("拒读","Rejected")} #${rejection.id}`, "bad");
        frameLink(row, v, rejection.seq);
        frameLink(row, v, rejection.source, t("来源","Source"));
        jump(row, v, rejection.end);
        add(row, "span", `${t("至有效返回","To usable return")}: ${time(rejection.reject_to_valid)} ms`, "subtle");
      }
      const wait = s.waits.find(w => w.next_call === id);
      if (wait) {
        const row = add(el, "div", null, "jumps");
        jump(row, v, wait.at, `wait #${wait.check}`);
        add(row, "span", `${t("至有效读取 / 自进入起","To usable read / from entry")}: ${time(wait.wait_read)} / ${time(wait.enter_read)} ms`, "subtle");
      }
      raw(el, t("调用、刷新和变图","Call, refreshes and changed frames"),
        {call:q, wait:wait ?? null, generations:s.generations.filter(g => g.call === id)}, "call");
    }
  }
  function check(parent, v, c) {
    const line = add(parent, "div", null, "check");
    line.dataset.check = `${c.action}:${c.check}`;
    const bar = add(line, "div", null, "spread");
    add(bar, "b", `${t("检查","Check")} ${identity(c.check)} · Effect ${identity(c.effect)} · ${c.original} → ${c.verdict ?? "—"}`);
    if (present(c.at)) jump(bar, v, c.at);
    else {
      jump(bar, v, c.drained, t("比较排空","Comparison drained"));
      add(line, "p", t("超时。保留实际前向；动作未记录该次判定，没有接受或消费。","Timed out. The physical forward is retained. The action recorded no verdict, acceptance or consumption for this check."), "warning");
    }
    const buttons = add(line, "div", null, "jumps");
    frameLink(buttons, v, c.before, t("前图","Before"));
    frameLink(buttons, v, c.after, t("后图","After"));
    jump(buttons, v, c.begin, t("评估开始","Evaluation begins"));
    add(line, "p", `p(accept, wait, retry) = [${c.probabilities.join(", ")}]`, "subtle");
    if (c.receipt) {
      const receipt = c.receipt;
      add(line, "p", `Receipt ${identity(receipt.id)} · logit ${receipt.logit} · mismatch ${receipt.mismatch}`, "subtle");
      if (pixels) {
        const view = details(line, t("比较输入：上为草稿，下为检查图","Receipt input: draft above, check below"));
        const img = image(view, `checks/${receipt.gray}.png`, `Receipt #${receipt.id} · ${receipt.gray}`, true);
        img.style.maxWidth = "100%";
      }
    }
    raw(line, t("原始输入、logits、概率和模型时刻","Inputs, logits, probabilities and model times"), c, "effect");
  }
  function actions(v) {
    const {r, s} = v;
    const box = details(v.el, `${t("动作、页面事实与核验","Actions, page effects and checks")} · ${r.actions.length}`, true);
    box.dataset.actions = String(r.actions.length);
    if (!r.actions.length) add(box, "p", t("明确没有派发。","No dispatch was recorded."), "subtle");
    for (const k of r.actions) {
      const a = s.actions[k], f = a.fact;
      const el = add(box, "div", null, "log");
      el.dataset.action = String(k);
      const bar = add(el, "div", null, "spread");
      add(bar, "strong", `#${k} · ${translated(kinds,a.kind)} ${a.goal} · v${a.version}`);
      add(bar, "span", a.terminal ?? t("无终态","No terminal verdict"), a.terminal === "accept" ? "ok" : "neutral");
      if (a.read_timeout || a.interrupted || a.input_blocked) {
        add(el, "p", a.read_timeout ? t("等待读取超时","Read timed out") : a.input_blocked
          ? t("输入受阻","Input blocked") : t("已中断","Interrupted"), "warning");
      }
      const links = add(el, "div", null, "jumps");
      frameLink(links, v, a.seq, t("动作前","Pre-action"));
      if (a.kind === "save") frameLink(links, v, a.draft_seq, t("草稿","Draft"));
      for (const [key, zh, en] of [
        ["issue","派发","Dispatch"], ["sent","派发返回","Dispatch returned"],
        ["observe","首次有效实读","First usable read"], ["terminal_at","末次判定","Terminal verdict"]
      ]) jump(links, v, a[key], t(zh,en));
      facts(el, [
        [t("输入 / 实际命中","Input / actual hit"),`${JSON.stringify(a.input)} / ${f.key ?? "—"}`],
        [t("原已就绪 / 本次新增访问","Ready before / new visit"),`${yes(f.ready_before)} / ${f.open ?? "—"}`],
        [t("写入 / 翻页","Write / flip"),`${f.write ? f.write.join(" · ") : "—"} / ${yes(f.flip)}`],
        [t("交付区间（T0，ms）","Delivery bracket (T0, ms)"),
          f.delivery ? `${time(f.delivery.interval[0],6)} → ${time(f.delivery.interval[1],6)}` : "—"],
        [t("受信任 / 边界两端","Trusted / boundary phases"),
          f.delivery ? `${yes(f.delivery.trusted)} · ${f.delivery.order.join(" → ")}` : "—"],
        [t("等待 / 拒读 / 评估","Waits / rejections / evaluations"),`${a.waits} / ${a.rejects} / ${a.effects}`]
      ]);
      const times = add(el, "div", null, "jumps");
      for (const [field, zh, en] of [
        ["mutation","访问或写入","Mutation"], ["applied","应用返回","Application returned"],
        ["timer_end","延迟任务结束","Timer end"]
      ]) if (present(f[field])) jump(times, v, f[field], t(zh,en));
      for (const c of a.checks) check(el, v, c);
      if (a.comparison_timeout) check(el, v, a.comparison_timeout);
      const receipt = f.delivery ? s.trusted[f.delivery.ordinal] : null;
      raw(el, t("动作与受信任事件 · page_ms 为页面独立时钟","Action and trusted event · separate page_ms clock"),
        {action:a, trusted:receipt}, "action");
    }
  }
  function eventList(parent, v, list, key, name) {
    const box = details(parent, `${name} · ${list.length}`);
    box.dataset.events = key;
    const body = add(box, "div");
    for (const e of list) {
      const row = add(body, "div", null, "jumps");
      row.dataset.event = `${key}:${e.id}`;
      jump(row, v, e.at);
      add(row, "span", `#${e.id} · ${e.kind}${e.point ? ` · ${e.point}` : ""}${present(e.action) ? ` · A${e.action}` : ""}`);
      if (e.permission?.reasons?.length) add(row, "span", e.permission.reasons.join(" · "), "bad");
      if (e.kind === "increment") add(row, "span", `${e.effect} ${JSON.stringify(e.value)}`, "neutral");
      if (present(e.frame)) frameLink(row, v, e.frame);
      if (present(e.entry_seq)) frameLink(row, v, e.entry_seq);
    }
    raw(box, t("逐事件原字段","Raw events"), list, key);
  }
  function partialSender(v) {
    const {s,r,el} = v;
    const sender = s.sender;
    if (!sender) return;
    const releases = sender.releases;
    const box = details(el, `${t("会话发令前缀","Session release prefix")} · ${releases.length}/41`);
    box.dataset.sender = sender.anchored ? "T0" : "relative";
    add(box, "p", sender.anchored
      ? t("时间相对于本会话 T0，单位为毫秒。","Times in ms from the session T0.")
      : t("缺少主机 T0。下表只保留相对第一条布置计划的间隔，不能补出请求到达或页面时刻。",
          "Host T0 is missing. Offsets from the first planned setup cannot supply request or page timestamps."), "subtle");
    if (r.request !== 0) {
      button(box, t("在首个请求查看完整前缀","View the full prefix at the first request"),
        () => select(display.index - r.request)).dataset.senderLink = s.name;
      return;
    }
    grid(box, [t("序号","Serial"), t("槽","Slot"), t("类型","Kind"), t("计划","Due"),
      t("唤醒","Wake"), t("入队","Enqueued"), t("通知","Notify"), t("通知结束","Notify end")],
      releases.map(e => [e.serial, e.slot, e.kind, ...["due","wake","inserted","notified","notify_end"].map(k => time(e[k],6))]));
    raw(box, t("发令原字段 · 纳秒","Release fields · ns"), sender, "sender");
  }
  function evidence(v) {
    const {s,r} = v;
    const own = e => e.version === r.version;
    const commandsHere = s.delta.filter(d => d.request === r.request);
    const policy = details(v.el, `${t("提议、候选与记忆","Proposals, candidates and memory")} · Delta × ${commandsHere.length}`);
    for (const d of commandsHere) {
      const row = add(policy, "div", null, "jumps");
      frameLink(row, v, d.seq);
      jump(row, v, d.start);
      const proposal = d.proposal === 12 ? "WAIT" : "ABCDEFGHIJKL"[d.proposal];
      add(row, "span", `${d.kind} · ${t(...commands[d.event])} → ${proposal} · ${t("状态推进","State advanced")} ${yes(d.advance)}`);
    }
    raw(policy, t("Delta、gate 原始向量和消费轨迹","Delta and gate vectors, consumer trace"), {
      delta:commandsHere, gate:s.gate.filter(g => r.actions.includes(g.action)), transactions:s.transactions.filter(own),
      commands:s.commands.filter(own), attempts:s.attempts.filter(a => a.owner === r.version), queries:s.queries.filter(own)
    }, "models");
    const sessionVersion = s.versions.find(own);
    const scope = details(v.el, t("版本、目标与发布边界","Versions, demands and publication boundaries"));
    facts(scope, [
      [t("登记 / 失效（T0，ms）","Registered / invalidated (T0, ms)"),
        `${time(sessionVersion.registered_at,6)} / ${time(sessionVersion.invalidated_at,6)}`],
      [t("本次派发 / 初读","Dispatches / initial read"),`${r.actions.length} / ${identity(r.calls[0])}`]
    ]);
    raw(scope, t("本请求及邻接版本","This request and adjacent versions"), {
      versions:s.versions.filter(e => Math.abs(e.version - r.version) <= 1),
      demands:s.demands.filter(own), boundaries:s.boundaries.filter(own),
      releases:s.releases.filter(e => e.slot === Math.floor(r.request / 2))
    }, "versions");
    eventList(v.el, v, s.events.filter(e => e.request === r.request), "events", t("控制和权限","Control and authority"));
    eventList(v.el, v, s.pages.filter(e => r.actions.includes(e.action)), "pages", t("页面事件与不可变快照","Page events and snapshots"));
    const draws = s.draws.filter(d => r.actions.includes(d.action) || (d.action === null && d.slot === Math.floor(r.request / 2)));
    const paints = details(v.el, `${t("绘制与截图覆盖","Paint and capture coverage")} · ${draws.length}`);
    for (const d of draws) {
      const change = s.changed_draws.find(x => x.draw === d.id);
      const row = add(paints, "div", null, "log");
      row.dataset.draw = String(d.id);
      const links = add(row, "div", null, "jumps");
      jump(links, v, d.ack, `${t("绘制确认","Paint ack")} #${d.id}`);
      if (change) {
        if (!change.frames.length) add(links, "span", t("覆盖缺口","Coverage gap"), "bad");
        else {
          add(links, "span", t("覆盖帧","Covered by"));
          for (const seq of change.frames) frameLink(links, v, seq);
        }
      } else add(links, "span", d.action === null ? t("布置","Setup") : t("无字节变化","Unchanged"), "subtle");
      if (pixels) {
        const img = image(details(row, t("绘制请求原图","Requested image")), `images/${d.rgb}.png`, `Draw #${d.id} · ${d.rgb}`, true);
        img.className = "still";
      }
      raw(row, t("原始时刻与变化区间","Paint clocks and change interval"), {draw:d, change:change ?? null}, "draw");
    }
    raw(v.el, t("整会话：初始化、版本、监督与成本","Session: initialization, versions, supervision and cost"), {
      supervision:s.supervision, phases:s.phases, initialization:s.initialization,
      initial_reads:s.calls.filter(q => q.purpose === "init"), initial_delta:s.delta.filter(d => d.kind === "init"),
      initial_draws:s.draws.filter(d => d.slot < 0), initial_commands:s.commands.filter(c => c.purpose === "init"),
      demands:s.demands, journal_bounds:s.journal_bounds, journal_offset:s.journal_offset, journal_end:s.journal_end,
      versions:s.versions, releases:s.releases, events:s.events.filter(e => e.request === null),
      pages:s.pages.filter(e => e.action === null), producer_end:s.producer_end, generations:s.generations,
      publication:s.publication, cost:s.cost, work:s.work, offline:s.offline,
      reader_segments:report.detail.segments.reader[r.pair], capture_segments:report.detail.segments.capture[r.pair]
    }, "session");
  }

  function panel(v) {
    const {r,s,arm} = v;
    const root = v.el = add($("comparison"), "article");
    root.dataset.arm = arm;
    root.dataset.session = s.name;
    root.dataset.request = String(r.request);
    root.dataset.version = r.version ?? "";
    root.dataset.status = r.status;
    const heading = add(root, "div", null, "spread");
    add(heading, "h2", `${arm} · ${arm === "C" ? t("原缓存","Original cache") : t("同帧前向","Same-frame forward")}`);
    add(heading, "span", translated(status,r.status), final(r).color);
    add(root, "p", `${s.name} · r${pad(r.request)} · ${t("版本","Version")} ${r.version ?? "—"} · ${t("会话顺位","Session order")} ${r.position + 1} · ${t("审核","Audit")} ${s.stage}`, "subtle");
    const metrics = add(root, "div", null, "metrics");
    for (const [name, value] of [
      [t("完成 / 实际达标 / 计划达标","Y / T_a / T_d"),`${r.Y} / ${r.T_a} / ${r.T_d}`],
      [t("从入队完成 · ms","Completion from a · ms"), time(r.completion_a)],
      [t("从计划完成 · ms","Completion from d · ms"), time(r.completion_d)],
      [t("入队至首派发 · ms","Arrival to dispatch · ms"),time(diff(r.times.issue, r.times.arrival))],
      [t("资格 / 强制","Eligible / forced"),`${r.eligible ?? "—"} / ${r.forced ?? "—"}`],
      [t("副作用可判明","Effects resolved"),yes(r.side_effects_known)]
    ]) {
      const cell = add(metrics, "div", null, "metric");
      add(cell, "small", name);
      add(cell, "b", value);
    }
    if (r.setup) add(root, "p", `${t("场景布置失败","Setup failed")} · ${r.setup}`, "warning");
    if (r.group_veto) add(root, "p", t("旧导航触发 O → V 整组否决。","Old navigation vetoed the O → V group."), "warning");
    for (const [identity, tags] of Object.entries(r.harm)) add(root, "p", `${identity} · ${tags.join(", ")}`, "warning");
    if (!s.verified) {
      root.dataset.hostOrigin = s.has_origin ? "T0" : "missing";
      add(root, "p", r.status === "not_launched"
        ? t("监督记录证明该会话未启动。保留原位置，不计完成。","Supervision confirms this session was never launched. It keeps its assigned positions with no credit.")
        : t("未核验会话：保留原位置和可筛选的部分事实。不能从缺失记录推断耗时或没有副作用。","Unverified session. Planned positions and surviving claims are retained. Missing records do not establish latency or absence of effects."), "warning");
      partialSender(v);
      if (!s.sender && r.status === "unknown" && !s.has_origin)
        add(root, "p", t("缺少主机 T0，无法核对请求和页面时刻。","Host T0 is missing. Request and page times are unavailable."), "subtle");
      if (r.seen) eventList(root, v, r.seen.page, "partial", t("剩余页面记录，未核验","Surviving page records, unverified"));
      if (s.unclaimed.length) {
        if (r.request === 0) {
          eventList(root, v, s.unclaimed, "unclaimed",
            t("整个会话 · 无法归属到请求的页面事件","Whole session · page events with no proven owner"));
        } else {
          button(root, t("查看全会话未认领的事件","View session events without an owner"), () => select(display.index - r.request));
        }
      }
    } else {
      const links = add(root, "div", null, "jumps");
      for (const key of ["arrival","read","issue","accept","commit","completion","until"]) {
        if (key !== "commit" || r.operation === "save") jump(links,v,r.times[key],translated(stages,key));
      }
      v.signals = s.frames.filter(f => present(f.output?.published_at));
      v.returns = r.calls.map(k => s.calls[k]).filter(q => present(q.raw));
      sourcePanel(v);
    }
    clocks(v);
    raw(root, t("请求原始字段与判分","Request fields and scoring"), r, "request");
    if (s.verified) {
      calls(v);
      actions(v);
      evidence(v);
    }
  }

  function span(v, points, timepoints) {
    const {r,s} = v;
    const base = origin(r);
    if (!present(base) || !s.verified) return;
    const include = (...values) => {
      for (const stamp of values) if (present(stamp)) points.push(stamp - base);
    };
    include(Math.floor(r.request / 2) * 1000 * MS, r.due, r.close, ...Object.values(r.times));
    if (r.revision) include(...["blocked","invalidated","handled","settled","released"].map(k => r.revision[k]));
    if (display.full) include(-s.cost.startup, 10000 * MS + s.cost.shutdown);
    const stamp = (...values) => {
      for (const value of values) if (present(value)) timepoints.add(value - base);
    };
    if (display.full) {
      for (const e of s.phases) stamp(e.at);
      for (const row of s.rows) stamp(...Object.values(row.times));
      stamp(s.producer_end.closing_at, s.producer_end.drained_at, s.journal_offset, s.journal_end, ...s.journal_bounds);
    }
    for (const a of s.attempts) if (display.full || a.owner === r.version) stamp(a.at);
    for (const c of s.commands) if (display.full || c.version === r.version) stamp(c.start, c.end, c.at);
    for (const d of s.demands) if (display.full || d.version === r.version) stamp(d.at);
    for (const q of s.queries) if (display.full || q.version === r.version) stamp(q.ready, q.end);
    for (const v of s.versions) if (display.full || v.version === r.version) {
      stamp(v.submitted_at, v.registered_at, v.invalidated_at, v.end);
    }
    const here = e => display.full || e.slot === Math.floor(r.request / 2);
    for (const e of s.releases) if (here(e)) stamp(e.due, e.wake, e.inserted, e.notified, e.notify_end);
    for (const e of s.events) if (display.full || e.request === r.request) {
      stamp(e.at, e.start, e.checked, e.ack, e.sender_ready, e.ready, e.t0, e.journal_at,
        e.permission?.at, e.permission?.finished, e.permission?.close);
    }
    for (const e of s.pages) if (here(e)) stamp(e.before, e.at, e.start, e.end);
    for (const d of s.draws) if (here(d)) stamp(d.start, d.show, d.ack, d.end);
    for (const d of s.delta) if (display.full || d.request === r.request) stamp(d.begin, d.start, d.end, d.return);
    for (const g of s.gate) if (display.full || r.actions.includes(g.action)) stamp(g.start, g.end);
    for (const g of s.generations) if (display.full || r.calls.includes(g.call)) stamp(g.start, g.end, g.after, g.boundary);
    for (const b of s.boundaries) if (display.full || b.version === r.version) stamp(b.at);
    for (const tx of s.transactions) if (display.full || tx.version === r.version) {
      const d = tx.delivery;
      stamp(tx.receipt_at, d?.queued, d?.start, d?.worker_start, d?.computed, d?.worker_end, d?.end, d?.duplicate_end,
        d?.redelivery?.at, d?.redelivery?.end);
    }
    for (const f of s.frames) {
      const e = f.entry, o = f.output, w = o?.worker;
      stamp(f.start_ns, f.start, f.cdp_end, f.decode_start, f.decode_end, f.returned, f.end_ns, f.frame_start, f.frame_end,
        e?.at, e?.decided, e?.reuse?.checked, e?.handoff?.checked, e?.dispatched, e?.submit_start, e?.submit_end,
        e?.returned, e?.capture_start, e?.cache?.start, e?.cache?.boundary, o?.entry, o?.source_start, o?.start,
        o?.end, o?.published_at, w?.see_start, w?.worker, w?.start, w?.end, w?.returned,
        w?.scope.start, w?.scope.bound_at, w?.scope.returned_at, w?.scope.end);
    }
    for (const q of s.calls) if (display.full || q.request === r.request) {
      stamp(q.after, q.start, q.exit, q.returned, q.classified);
      for (const read of [...q.rejections, q.raw]) if (read) stamp(read.start, read.end, read.after, read.boundary);
    }
    for (const a of s.actions) if (display.full || a.request === r.request) {
      stamp(a.issue, a.sent, a.draft_at, a.expect_start, a.expected_at, a.blocked_at,
        a.fact.mutation_start, a.fact.mutation, a.fact.application_start, a.fact.applied, a.fact.timer_end);
      for (const [at] of a.guards) stamp(at);
      if (a.fact.delivery) stamp(...a.fact.delivery.interval);
      for (const c of [...a.checks, a.comparison_timeout]) if (c) {
        stamp(c.begin, c.start, c.end, c.return, c.at, c.drained, c.receipt?.begin, c.receipt?.start,
          c.receipt?.end, c.receipt?.return);
      }
    }
  }
  const pct = value => `${100 * (value - low) / (high - low)}%`;
  function lane(v) {
    const {s,r,arm} = v;
    const base = origin(r);
    const row = add($("rails"), "div", null, "track");
    add(row, "strong", arm, arm.toLowerCase());
    if (!present(base) || !s.verified) {
      add(row, "span", !present(base) ? t("缺实际入队时刻","Missing arrival") : t("没有经核验的时序","No verified timeline"), "subtle");
      return;
    }
    const rail = add(row, "div", null, "lane");
    const interval = (start, end, n, kind) => {
      if (!present(start) || !present(end)) return;
      const a = Math.max(start - base, low), b = Math.min(end - base, high);
      if (a > b) return;
      const block = add(rail, "i", null, `block ${kind}`);
      block.style.top = `${3 + n * 9}px`;
      block.style.left = pct(a);
      block.style.width = `${100 * (b - a) / (high - low)}%`;
    };
    for (const f of s.frames) {
      interval(f.start_ns, f.end_ns, 0, "capture");
      const o = f.output;
      if (o?.worker) interval(o.worker.start, o.worker.end, 1, itemAt(s,o.entry_seq)?.forced ? "force" : "forward");
    }
    for (const a of s.actions) if (display.full || a.request === r.request) {
      interval(a.issue, a.sent, 2, "input");
      for (const check of [...a.checks, a.comparison_timeout]) if (check) {
        interval(check.begin, check.at ?? check.drained, 3, "judge");
      }
    }
    for (const old of s.rows) {
      if (display.full || r.request === old.request || r.settle_blocks.some(pair => pair[0] === old.request)) {
        interval(old.times.settle_start, old.times.settle_end, 2, "drain");
      }
    }
    for (const [at, kind, label] of [
      [0, "", t("起点","Origin")], [r.deadline, "limit", t("时限","Deadline")],
      [diff(r.times.until,base), "expiry", t("权限右界","Authority boundary")]
    ]) {
      if (present(at) && low <= at && at <= high) {
        const mark = add(rail, "i", null, `stamp ${kind}`);
        mark.style.left = pct(at);
        mark.title = `${label} · ${at} ns`;
      }
    }
    v.cursor = add(rail, "i", null, "stamp cursor");
  }
  function rails() {
    $("rails").replaceChildren();
    $("full").checked = display.full;
    const points = [0], all = new Set();
    for (const v of panels) {
      v.cursor = null;
      span(v, points, all);
    }
    low = Math.min(...points);
    high = Math.max(...points, 1);
    for (const p of points) all.add(p);
    for (const v of panels) {
      if (v.s.verified && present(origin(v.r))) all.add(v.r.deadline);
      lane(v);
    }
    steps = [...all].filter(n => low <= n && n <= high).sort((a,b) => a - b);
    $("clock").min = String(low);
    $("clock").max = String(high);
    const active = panels.some(v => present(origin(v.r)) && v.s.verified);
    $("clock").disabled = $("zero").disabled = !active;
    $("play").disabled = !active || imageFailure;
    $("rails").dataset.steps = String(steps.length);
  }
  function setPosition(at, focus = null, target = null) {
    display.at = Math.max(low, Math.min(high, Math.round(at)));
    $("clock").value = String(display.at);
    $("elapsed").textContent = `${time(display.at,6)} ms`;
    $("elapsed").dataset.ns = String(display.at);
    $("back").disabled = $("clock").disabled || display.at <= low;
    $("forward").disabled = $("clock").disabled || display.at >= high;
    for (const v of panels) {
      if (v.cursor) v.cursor.style.left = pct(display.at);
      updateFrame(v, v === focus ? target : null);
    }
  }
  function stop() {
    cancelAnimationFrame(playback);
    playback = 0;
    $("play").textContent = t("播放 · ¼×","Play · ¼×");
    $("play").setAttribute("aria-pressed","false");
  }
  function seek(v, stamp, frame) {
    stop();
    const at = diff(stamp, origin(v.r));
    if (!present(at)) return;
    if (at < low || at > high) {
      display.full = true;
      rails();
    }
    setPosition(at, v, frame);
  }
  function showFrame(v, seq) {
    if (!Number.isInteger(seq) || seq < 1 || seq > v.s.frames.length) return;
    const frame = itemAt(v.s, seq);
    seek(v, frame.end_ns, frame);
  }
  function step(direction) {
    if ($("clock").disabled) return;
    stop();
    let left = 0, right = steps.length;
    while (left < right) {
      const mid = Math.floor((left + right) / 2);
      if (direction > 0 ? steps[mid] <= display.at : steps[mid] < display.at) left = mid + 1;
      else right = mid;
    }
    const stamp = steps[direction > 0 ? left : left - 1];
    if (present(stamp)) setPosition(stamp);
  }
  function play() {
    if (playback) return stop();
    if ($("play").disabled) return;
    const first = performance.now(), offset = display.at >= high ? low : display.at;
    $("play").textContent = t("暂停","Pause");
    $("play").setAttribute("aria-pressed","true");
    const tick = now => {
      setPosition(offset + Math.max(0, now - first) * MS / 4);
      if (display.at >= high) stop();
      else playback = requestAnimationFrame(tick);
    };
    playback = requestAnimationFrame(tick);
  }
  function select(index, at = 0) {
    if (!Number.isInteger(index) || index < 0 || index >= choices.length) return;
    stop();
    display.index = index;
    navigation();
    $("comparison").replaceChildren();
    panels = current().sides.map(v => ({...v}));
    for (const v of panels) panel(v);
    rails();
    setPosition(at);
  }
  function move(direction) {
    if (!selected.length) return;
    const candidate = direction > 0
      ? selected.find(n => n > display.index) ?? selected[0]
      : selected.findLast(n => n < display.index) ?? selected.at(-1);
    select(candidate);
  }
  $("language").onclick = () => {
    display.lang ^= 1;
    overview();
    select(display.index, display.at);
  };
  $("pair").onchange = e => select(20 * Number(e.target.value) + current().request);
  $("filter").onchange = e => {
    display.filter = e.target.value;
    selected = indexed.find(o => o.key === display.filter).ids;
    if (selected.length && !selected.includes(display.index)) move(1);
    else navigation();
  };
  $("previous").onclick = () => move(-1);
  $("next").onclick = () => move(1);
  $("anchor").onchange = e => {
    display.anchor = e.target.value;
    select(display.index);
  };
  $("full").onchange = e => {
    stop();
    display.full = e.target.checked;
    rails();
    setPosition(display.at);
  };
  $("clock").oninput = e => {
    stop();
    setPosition(e.target.valueAsNumber);
  };
  $("back").onclick = () => step(-1);
  $("forward").onclick = () => step(1);
  $("zero").onclick = () => { stop(); setPosition(0); };
  $("play").onclick = play;
  $("close").onclick = () => $("zoom").close();
  $("large").onerror = imageError;
  $("zoom").onclose = () => $("large").removeAttribute("src");
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  document.addEventListener("keydown", e => {
    if (e.altKey || e.metaKey || e.ctrlKey || $("zoom").open || e.target.matches("input,select,textarea")) return;
    if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else if (e.key.toLowerCase() === "p") move(-1);
    else if (e.key.toLowerCase() === "n") move(1);
    else return;
    e.preventDefault();
  });
  overview();
  select(0);
  document.documentElement.dataset.ready = "force01";
})();

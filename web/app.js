/* llama-controller dashboard — no framework, no build step. */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  models: [],
  selected: null,
  servers: [],          // one entry per llama-server this controller runs
  info: null,
  logs: [],
  mode: "single",       // single | router
  settings: { config: {}, auth: {} },
  extraArgs: { single: "", router: "" },
  bench: { path: null, results: [], running: false },
  expandedRouters: new Set(),
  serverSignature: null,
  series: { cpu: [], mem: [], proc: [] },
  gpuCount: 0,
  maxPoints: 120,
};

// Chart colours come from the stylesheet so the graphs follow the system's
// light and dark setting with everything else; a canvas cannot inherit a CSS
// variable, so each is read at paint time.
function paint(name, fallback) {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}
const GPU_KEYS = ["--purple", "--red", "--teal", "--yellow"];
const gpuColor = (i) => paint(GPU_KEYS[i % GPU_KEYS.length], "#a371f7");
const LIVE = ["starting", "ready", "stopping"];

/* --------------------------------------------------------------- helpers */

function bytes(n) {
  if (!n && n !== 0) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(n < 10 && i > 0 ? 1 : 0)} ${units[i]}`;
}

function duration(seconds) {
  if (!seconds) return "";
  const s = Math.floor(seconds % 60);
  const m = Math.floor((seconds / 60) % 60);
  const h = Math.floor(seconds / 3600);
  return h ? `${h}h ${m}m` : m ? `${m}m ${s}s` : `${s}s`;
}

function escapeHtml(text) {
  return String(text).replace(/[&<>"]/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function authToken() { return localStorage.getItem("llamactl.token") || ""; }

async function api(path, options = {}) {
  const token = authToken();
  const response = await fetch(path, {
    ...options,
    headers: {
      "content-type": "application/json",
      ...(token ? { authorization: `Bearer ${token}` } : {}),
      ...(options.headers || {}),
    },
  });
  if (response.status === 401) {
    const entered = prompt("This controller needs a token.\n\nIt is in config.json on the host, or run the controller with --no-auth to get back in.");
    if (entered) {
      localStorage.setItem("llamactl.token", entered.trim());
      return api(path, options);   // one retry with the new token
    }
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.detail || data.error || response.statusText);
    error.status = response.status;
    throw error;
  }
  return data;
}

/* ------------------------------------------------------------ sparklines */

function drawSpark(canvas, values, color, max) {
  if (!canvas) return;
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
    canvas.width = width * ratio;
    canvas.height = height * ratio;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (!values.length) return;

  const ceiling = max || Math.max(1, ...values) * 1.15;
  const step = width / Math.max(1, state.maxPoints - 1);
  const y = (v) => height - (Math.min(v, ceiling) / ceiling) * (height - 2) - 1;
  const x = (i) => width - (values.length - 1 - i) * step;

  ctx.strokeStyle = paint("--separator-opaque", "#2a313c");
  ctx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75]) {
    ctx.beginPath();
    ctx.moveTo(0, height * frac);
    ctx.lineTo(width, height * frac);
    ctx.stroke();
  }

  ctx.beginPath();
  values.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  ctx.lineTo(x(values.length - 1), height);
  ctx.lineTo(x(0), height);
  ctx.closePath();
  const gradient = ctx.createLinearGradient(0, 0, 0, height);
  gradient.addColorStop(0, color + "44");
  gradient.addColorStop(1, color + "00");
  ctx.fillStyle = gradient;
  ctx.fill();
}

function push(series, value) {
  const arr = (state.series[series] ||= []);
  arr.push(value);
  if (arr.length > state.maxPoints) arr.shift();
}

/* -------------------------------------------------------------- GPU cards */

function memPercent(gpu) {
  if (!gpu.mem_total || gpu.mem_used === null || gpu.mem_used === undefined) return null;
  return Math.round((gpu.mem_used / gpu.mem_total) * 100);
}

function ensureGpuCards(gpus) {
  if (state.gpuCount === gpus.length) return;
  state.gpuCount = gpus.length;
  const host = $("#gpu-cards");
  if (!gpus.length) {
    host.innerHTML = `<div class="card"><div class="card-head"><h3>GPU</h3>
      <span class="value">n/a</span></div>
      <div class="card-foot"><span class="dim tiny">no supported GPU detected</span></div></div>`;
    return;
  }
  host.innerHTML = gpus.map((gpu, i) => `
    <div class="card">
      <div class="card-head">
        <h3 title="${escapeHtml(gpu.name || "")}">${escapeHtml(gpu.vendor || "GPU")}${gpus.length > 1 ? ` #${i}` : ""}</h3>
        <span class="value" id="gpu-value-${i}">—</span>
      </div>
      <canvas class="spark" data-series="gpu${i}"></canvas>
      <div class="bar"><div class="bar-fill alt" id="gpu-bar-${i}"></div></div>
      <div class="card-foot"><span id="gpu-extra-${i}" class="dim tiny">—</span></div>
    </div>`).join("");
}

function renderGpus(gpus) {
  ensureGpuCards(gpus);
  gpus.forEach((gpu, i) => {
    const color = gpuColor(i);
    const pct = memPercent(gpu);
    if (gpu.busy !== null && gpu.busy !== undefined) {
      push(`gpu${i}`, gpu.busy);
      $(`#gpu-value-${i}`).textContent = `${Math.round(gpu.busy)}%`;
    } else {
      $(`#gpu-value-${i}`).textContent = pct !== null ? `${pct}%` : "—";
    }
    drawSpark($(`canvas[data-series="gpu${i}"]`), state.series[`gpu${i}`] || [], color, 100);
    $(`#gpu-bar-${i}`).style.width = `${pct ?? 0}%`;

    const bits = [];
    if (gpu.mem_total) bits.push(`${gpu.mem_label || "mem"} ${bytes(gpu.mem_used)}/${bytes(gpu.mem_total)}`);
    if (gpu.extra && gpu.extra.gtt_total && gpu.mem_label !== "GTT") bits.push(`GTT ${bytes(gpu.extra.gtt_used)}`);
    if (gpu.temp) bits.push(`${gpu.temp}°C`);
    if (gpu.power) bits.push(`${gpu.power} W`);
    if (gpu.clock_mhz) bits.push(`${Math.round(gpu.clock_mhz)} MHz`);
    if (gpu.busy === null || gpu.busy === undefined) bits.push("busy% not exposed");
    $(`#gpu-extra-${i}`).textContent = bits.join(" · ") || gpu.name || "—";
  });
}

/* --------------------------------------------------------------- metrics */

function renderMetrics(sample) {
  const { cpu, mem } = sample;

  push("cpu", cpu.percent);
  $("#cpu-value").textContent = `${cpu.percent.toFixed(0)}%`;
  drawSpark($('canvas[data-series="cpu"]'), state.series.cpu, paint("--accent", "#58a6ff"), 100);
  const cores = $("#cpu-cores");
  if (cores.children.length !== cpu.per_core.length) {
    cores.innerHTML = cpu.per_core.map(() => '<div class="core"></div>').join("");
  }
  cpu.per_core.forEach((v, i) => {
    cores.children[i].style.height = `${Math.max(2, v)}%`;
    cores.children[i].style.opacity = 0.35 + (v / 100) * 0.65;
  });
  $("#cpu-extra").textContent =
    `load ${sample.load.map((v) => v.toFixed(2)).join(" ")}` +
    (sample.cpu_temp ? ` · ${sample.cpu_temp}°C` : "");

  push("mem", mem.percent);
  $("#mem-value").textContent = `${mem.percent.toFixed(0)}%`;
  $("#mem-bar").style.width = `${mem.percent}%`;
  drawSpark($('canvas[data-series="mem"]'), state.series.mem, paint("--green", "#3fb950"), 100);
  $("#mem-extra").textContent =
    `${bytes(mem.used)} / ${bytes(mem.total)} · ${bytes(mem.available)} free` +
    (mem.swap_total ? ` · swap ${bytes(mem.swap_used)}` : "");

  renderGpus(sample.gpus || []);

  const totals = sample.process_total || { count: 0 };
  if (totals.count) {
    push("proc", totals.cpu_percent);
    $("#proc-value").textContent = `${totals.cpu_percent.toFixed(0)}%`;
    drawSpark($('canvas[data-series="proc"]'), state.series.proc, paint("--orange", "#d29922"), null);
    $("#proc-extra").textContent =
      `${totals.count} process${totals.count === 1 ? "" : "es"} · RSS ${bytes(totals.rss)} · ${totals.threads} threads`;
  } else {
    $("#proc-value").textContent = "—";
    $("#proc-extra").textContent = "nothing running";
    state.series.proc = [];
    drawSpark($('canvas[data-series="proc"]'), [], paint("--orange", "#d29922"), null);
  }
}

/* --------------------------------------------------------------- servers */

function serverMeta(server) {
  const meta = [];
  if (server.pid) meta.push(`pid ${server.pid}`);
  if (server.load_seconds) meta.push(`loaded in ${server.load_seconds}s`);
  if (server.uptime) meta.push(`up ${duration(server.uptime)}`);
  if (server.process) meta.push(`${server.process.cpu_percent.toFixed(0)}% CPU · ${bytes(server.process.rss)}`);
  const gpu = server.process && server.process.gpu;
  if (gpu) {
    const parts = [];
    if (gpu.percent !== null && gpu.percent !== undefined) parts.push(`${gpu.percent.toFixed(0)}% GPU`);
    if (gpu.vram) parts.push(`VRAM ${bytes(gpu.vram)}`);
    if (gpu.gtt) parts.push(`GTT ${bytes(gpu.gtt)}`);
    if (parts.length) meta.push(parts.join(" · "));
  }
  const gen = server.stats && server.stats.generation;
  if (gen && gen.tokens_per_second) meta.push(`${gen.tokens_per_second.toFixed(1)} tok/s`);
  if (server.model_meta && server.model_meta.n_ctx) meta.push(`ctx ${server.model_meta.n_ctx.toLocaleString()}`);
  return meta.join(" · ");
}

function serverCard(server) {
  const host = ["0.0.0.0", "::", ""].includes(server.bind_host) ? location.hostname : server.bind_host;
  const url = `http://${host}:${server.bind_port}`;
  const stopped = !server.pid;

  return `<div class="server" data-id="${server.id}">
      <div class="server-head">
        <span class="pill" data-state="${server.state}">${server.state}</span>
        <span class="server-name">${escapeHtml(server.model_name)}</span>
        <a class="endpoint" href="${url}" target="_blank" rel="noopener">${escapeHtml(url)}</a>
        <span class="server-actions">
          <button class="btn small" data-action="restart" data-id="${server.id}">Restart</button>
          <button class="btn small ${stopped ? "" : "danger"}" data-action="${stopped ? "remove" : "stop"}"
                  data-id="${server.id}">${stopped ? "Remove" : "Stop"}</button>
        </span>
      </div>
      <div class="server-meta dim tiny">${serverMeta(server) || "&nbsp;"}</div>
      ${server.argv && server.argv.length ? `<details class="argv">
        <summary>command</summary><pre>${escapeHtml(server.argv.join(" "))}</pre></details>` : ""}
      ${server.last_error ? `<div class="server-error tiny">${escapeHtml(server.last_error)}</div>` : ""}
      ${server.is_router ? routerModels(server) : ""}
    </div>`;
}

function routerModels(server) {
  if (!server.router_models.length) {
    return '<div class="router-models dim tiny">router has no models yet</div>';
  }
  const open = state.expandedRouters.has(server.id);
  const loadedModels = server.router_models.filter((m) => m.status === "loaded");
  const rows = server.router_models.map((m) => {
    const loaded = m.status === "loaded";
    // the router reports the argv it will use, which is the only real proof
    // that a per-model preset reached the model
    const detail = (m.args && m.args.length) ? `<details class="argv router-argv">
        <summary>settings this model will start with</summary>
        <pre>${escapeHtml(m.args.join(" "))}</pre>
        ${m.preset ? `<pre class="preset-ini">${escapeHtml(m.preset)}</pre>` : ""}
      </details>` : "";
    return `<div class="router-row-wrap"><div class="router-row">
        <span class="dot-state ${loaded ? "on" : ""}"></span>
        <span class="router-id" title="${escapeHtml(m.id)}">${escapeHtml(m.id)}</span>
        <span class="dim tiny">${escapeHtml(m.source || "")}</span>
        <button class="btn small ghost" data-router="${loaded ? "unload" : "load"}"
                data-id="${server.id}" data-model="${escapeHtml(m.id)}">${loaded ? "Unload" : "Load"}</button>
      </div>${detail}</div>`;
  }).join("");
  // collapsed by default: the summary already says what is resident
  const resident = loadedModels.length
    ? loadedModels.map((m) => escapeHtml(m.id.split("/").pop())).join(", ")
    : "none loaded";
  return `<div class="router-models">
      <div class="router-summary" data-toggle="${server.id}">
        <span class="chevron ${open ? "open" : ""}">▸</span>
        <span class="dim tiny">${server.router_models.length} models · ${loadedModels.length}/${server.params.models_max} loaded</span>
        <span class="dim tiny resident">${resident}</span>
      </div>
      <div class="router-rows ${open ? "" : "hidden"}">${rows}</div>
    </div>`;
}

function renderServers(servers) {
  state.servers = servers;
  const live = servers.filter((s) => LIVE.includes(s.state));
  const ready = servers.filter((s) => s.state === "ready");

  const pill = $("#summary-pill");
  pill.textContent = live.length ? `${live.length} running` : "no servers";
  pill.dataset.state = ready.length ? "ready" : live.length ? "starting" : "stopped";
  $("#summary-detail").textContent = ready.length
    ? ready.map((s) => `${s.model_name} :${s.bind_port}`).join(" · ")
    : "";
  $("#btn-stop-all").disabled = !live.length;

  // Rebuild only when something structural changed; otherwise just refresh the
  // volatile numbers, so the list does not flicker or lose scroll every second.
  const signature = JSON.stringify(servers.map((s) => [
    s.id, s.state, s.pid, s.bind_port, s.model_name, s.last_error,
    state.expandedRouters.has(s.id),
    s.router_models.map((m) => m.id + m.status),
  ]));
  const list = $("#server-list");
  if (signature === state.serverSignature) {
    for (const server of servers) {
      const meta = list.querySelector(`.server[data-id="${server.id}"] .server-meta`);
      if (meta) meta.textContent = serverMeta(server);
    }
    syncInstanceSelects(servers);
    return;
  }
  state.serverSignature = signature;

  list.innerHTML = servers.length
    ? servers.map(serverCard).join("")
    : '<p class="empty">no servers started yet</p>';

  list.querySelectorAll(".router-summary").forEach((row) => {
    row.onclick = () => {
      const id = +row.dataset.toggle;
      if (state.expandedRouters.has(id)) state.expandedRouters.delete(id);
      else state.expandedRouters.add(id);
      state.serverSignature = null;
      renderServers(state.servers);
    };
  });

  list.querySelectorAll("button[data-action]").forEach((button) => {
    button.onclick = async () => {
      const { action, id } = button.dataset;
      button.disabled = true;
      try {
        await api(`/api/server/${action}`, { method: "POST", body: JSON.stringify({ id: +id }) });
      } catch (err) {
        alert(err.message);
        button.disabled = false;
      }
    };
  });
  list.querySelectorAll("button[data-router]").forEach((button) => {
    button.onclick = async () => {
      const label = button.textContent;
      button.disabled = true;
      button.textContent = button.dataset.router === "load" ? "loading…" : "unloading…";
      try {
        await api(`/api/router/${button.dataset.router}`, {
          method: "POST",
          body: JSON.stringify({ id: +button.dataset.id, model: button.dataset.model }),
        });
      } catch (err) {
        alert(err.message);
        button.textContent = label;
        button.disabled = false;
      }
    };
  });

  syncInstanceSelects(servers);
  if (state.mode === "router") renderSharedNote();
  $$(".model").forEach((el) => {
    const running = servers.find((s) => s.model_path === el.dataset.path && s.pid);
    el.classList.toggle("running", Boolean(running));
  });
}

function renderAutostart(entries) {
  state.autostart = entries;
  const hint = $("#servers-hint");
  if (!entries.length) {
    hint.textContent = "nothing starts automatically";
    hint.title = "";
    return;
  }
  const names = entries.map((e) => {
    const params = e.params || {};
    return params.mode === "router"
      ? `router:${params.models_dir.split("/").pop()}`
      : e.model_path.split("/").pop();
  });
  hint.textContent = `on startup: ${names.length} server${names.length === 1 ? "" : "s"}`;
  hint.title = names.join("\n");
}

function syncInstanceSelects(servers) {
  const options = servers
    .filter((s) => LIVE.includes(s.state))
    .map((s) => `<option value="${s.id}">${escapeHtml(s.model_name)} :${s.bind_port}</option>`)
    .join("");

  const logSelect = $("#log-instance");
  const keepLog = logSelect.value;
  logSelect.innerHTML = `<option value="">all servers</option>${options}`;
  logSelect.value = keepLog;

  const chatSelect = $("#chat-instance");
  const keepChat = chatSelect.value;
  chatSelect.innerHTML = options || '<option value="">no server running</option>';
  if ([...chatSelect.options].some((o) => o.value === keepChat)) chatSelect.value = keepChat;
  updateChatModels();
}

function updateChatModels() {
  const server = state.servers.find((s) => String(s.id) === $("#chat-instance").value);
  const select = $("#chat-model");
  if (server && server.is_router && server.router_models.length) {
    const keep = select.value;
    select.innerHTML = server.router_models
      .map((m) => `<option value="${escapeHtml(m.id)}">${escapeHtml(m.id)}${m.status === "loaded" ? " ✓" : ""}</option>`)
      .join("");
    if ([...select.options].some((o) => o.value === keep)) select.value = keep;
    select.hidden = false;
  } else {
    select.hidden = true;
    select.innerHTML = "";
  }
  $("#chat-send").disabled = !(server && server.state === "ready");
}

/* ---------------------------------------------------------------- models */

function modelRow(model) {
  const meta = [];
  if (model.quant || model.quant_guess) meta.push(`<span class="tag">${model.quant || model.quant_guess}</span>`);
  if (model.size_label || model.size_guess) meta.push(model.size_label || model.size_guess);
  if (model.architecture) meta.push(model.architecture);
  meta.push(bytes(model.size));
  if (model.n_ctx_train) meta.push(`ctx ${model.n_ctx_train.toLocaleString()}`);
  if (model.n_layer) meta.push(`${model.n_layer}L`);
  const repo = model.repo ? `<div class="model-repo">${escapeHtml(model.repo)}</div>` : "";
  return `<div class="model" data-path="${escapeHtml(model.path)}" title="${escapeHtml(model.path)}">
      <div class="model-name">${escapeHtml(model.name)}</div>
      ${repo}
      <div class="model-meta">${meta.join(" ")}</div>
    </div>`;
}

function renderModels() {
  const filter = $("#model-filter").value.toLowerCase();
  const visible = state.models.filter((m) => m.name.toLowerCase().includes(filter));
  const list = $("#model-list");
  list.innerHTML = visible.length
    ? visible.map(modelRow).join("")
    : '<p class="empty">no .gguf files found</p>';

  list.querySelectorAll(".model").forEach((el) => {
    el.classList.toggle("selected", el.dataset.path === state.selected);
    el.classList.toggle("running",
      state.servers.some((s) => s.model_path === el.dataset.path && s.pid));
    el.onclick = () => selectModel(el.dataset.path);
  });
}

function selectModel(path) {
  state.selected = path;
  const model = state.models.find((m) => m.path === path);
  if (model && model.params) {
    setParams(model.params);
    state.extraArgs.single = model.params.extra_args || "";
    if (state.mode === "router") $("#p-extra").value = state.extraArgs.router || "";
  }
  setMode("single");
  renderModels();
  updateStartButton();
  updatePreview();
}

async function loadModels() {
  try {
    const data = await api("/api/models");
    state.models = data.models;
    $("#model-count").textContent = data.models.length || "";
    renderScanDetails(data);
    renderModels();
    renderManage(data);
  } catch (err) {
    $("#model-list").innerHTML = `<p class="empty">scan failed: ${escapeHtml(err.message)}</p>`;
  }
}

/* Folder list and skipped files, kept behind the ⓘ button so the card stays short. */
function renderScanDetails(data) {
  const byReason = new Map();
  for (const item of data.skipped || []) {
    byReason.set(item.reason, (byReason.get(item.reason) || 0) + 1);
  }
  const skipped = [...byReason].map(([reason, n]) => `<div>${n} × ${escapeHtml(reason)}</div>`);
  $("#model-dirs").innerHTML = `
    <div class="drawer-title">scanned</div>
    ${data.dirs.map((d) => `<div>${escapeHtml(d)}</div>`).join("")}
    ${skipped.length ? `<div class="drawer-title">skipped</div>${skipped.join("")}` : ""}`;
  $("#model-dirs").title = (data.skipped || [])
    .map((s) => `${s.name} — ${s.reason}`).join("\n");
}

/* -------------------------------------------------------------- benchmark */

function presetCell(model) {
  const p = model.params || {};
  const saved = model.has_preset;
  const bits = [
    `${p.n_gpu_layers} GPU`,
    `${(p.ctx_size / 1024).toFixed(p.ctx_size % 1024 ? 1 : 0)}k ctx`,
  ];
  if (p.threads) bits.push(`${p.threads}t`);
  if (p.parallel > 1) bits.push(`${p.parallel} slots`);
  if ((p.extra_args || "").trim()) bits.push("+args");
  return `<span class="${saved ? "preset saved" : "preset"}"
      title="${saved ? "saved for this model" : "controller defaults"}: ${escapeHtml(JSON.stringify(p))}">${bits.join(" · ")}</span>`;
}

function benchCell(model) {
  const best = model.benchmark && model.benchmark.best;
  if (!best) return '<span class="dim">—</span>';
  const value = best.generate_tps ? `${best.generate_tps} t/s`
    : best.embed_ms ? `${best.embed_ms} ms` : "—";
  return `<span title="${escapeHtml(best.label || "")}">${value}</span>`;
}

function spread(result) {
  if (!result.spread || result.runs < 2) return "";
  return `<div class="dim tiny">${result.spread[0]}–${result.spread[1]} over ${result.runs}</div>`;
}

function benchRow(result, index) {
  const failed = Boolean(result.error);
  const speed = result.mode === "embedding"
    ? `<td class="num">${result.prompt_tps ?? "—"}</td>
       <td class="num"><strong>${result.embed_ms} ms</strong>${spread(result)}</td>`
    : `<td class="num">${result.prompt_tps ?? "—"}</td>
       <td class="num"><strong>${result.generate_tps ?? "—"}</strong>${spread(result)}</td>`;
  const detail = failed
    ? `<td colspan="3" class="dim">${escapeHtml(result.error)}</td>`
    : `<td class="num">${result.load_seconds ?? "—"}s</td>${speed}`;
  return `<tr data-index="${index}">
      <td>${escapeHtml(result.label || `config ${index + 1}`)}</td>
      ${detail}
      <td class="right">${failed ? "" :
        `<button class="btn small" data-bench-apply="${index}">Use</button>`}</td>
    </tr>`;
}

function renderBenchRows() {
  const rows = $("#bench-rows");
  const results = state.bench.results;
  const embedding = results.some((r) => r.mode === "embedding");
  $("#bench-speed-head").textContent = embedding ? "Embed" : "Generate";
  rows.innerHTML = results.map(benchRow).join("") ||
    '<tr><td colspan="5" class="dim">waiting for the first result…</td></tr>';
  if (state.bench.pending) {
    rows.insertAdjacentHTML("beforeend",
      `<tr><td colspan="5" class="dim">${escapeHtml(state.bench.pending)}</td></tr>`);
  }
  // embedding runs are ranked by latency, where lower wins
  const chat = results.filter((r) => r.generate_tps).sort((a, b) => b.generate_tps - a.generate_tps);
  const embed = results.filter((r) => r.embed_ms).sort((a, b) => a.embed_ms - b.embed_ms);
  const best = chat[0] || embed[0];
  rows.querySelectorAll("tr").forEach((tr) => {
    const index = +tr.dataset.index;
    tr.classList.toggle("winner", Boolean(best) && results[index] === best);
  });
  rows.querySelectorAll("button[data-bench-apply]").forEach((button) => {
    button.onclick = () => applyBenchmark(results[+button.dataset.benchApply]);
  });
}

function parseList(value, cast = Number) {
  return value.split(",").map((s) => s.trim()).filter(Boolean)
    .map((s) => (cast === Number ? Number(s) : s))
    .filter((v) => cast !== Number || Number.isFinite(v));
}

function currentSweep() {
  const sweep = {
    n_gpu_layers: parseList($("#b-ngl").value),
    threads: parseList($("#b-threads").value),
    ctx_size: parseList($("#b-ctx").value),
    batch_size: parseList($("#b-batch").value),
    flash_attn: parseList($("#b-fa").value, String),
  };
  for (const key of Object.keys(sweep)) if (!sweep[key].length) delete sweep[key];
  return sweep;
}

async function previewSweep() {
  const repeats = +$("#b-repeats").value || 1;
  try {
    const data = await api("/api/bench/preview", {
      method: "POST",
      body: JSON.stringify({ model_path: state.bench.path, sweep: currentSweep() }),
    });
    // roughly a load plus a probe per run; enough to warn before a long sweep
    // one extra run per configuration is measured and discarded as warm-up
    const seconds = data.count * (8 + (repeats + (repeats > 1 ? 1 : 0)) * 12);
    const asked = parseList($("#b-ngl").value).length;
    const kept = new Set(data.candidates.map((c) => c.n_gpu_layers)).size;
    const clamped = state.bench.layers && asked > kept
      ? ` · offload values above ${state.bench.layers} layers mean the same thing and were merged` : "";
    $("#bench-estimate").textContent =
      `${data.count} configuration${data.count === 1 ? "" : "s"} × ${repeats} run${repeats === 1 ? "" : "s"} — roughly ${duration(seconds) || "a moment"}${clamped}`;
  } catch (err) {
    $("#bench-estimate").textContent = err.message;
  }
}

async function openBenchmark(path) {
  state.bench = { path, results: [], pending: "", running: false };
  $("#bench-panel").hidden = false;
  $("#bench-setup").hidden = false;
  $("#bench-cancel").hidden = true;
  $("#bench-title").textContent = `Tune ${path.split("/").pop()}`;
  $("#bench-note").textContent = "";
  $("#bench-rows").innerHTML = "";
  $("#bench-panel").scrollIntoView({ block: "start" });

  const info = await api(`/api/bench/candidates?model_path=${encodeURIComponent(path)}`);
  state.bench.layers = info.layers;
  $("#b-ngl-hint").textContent = info.layers
    ? `-ngl, this model has ${info.layers} layers` : "-ngl";
  $("#b-ngl").value = (info.suggested.n_gpu_layers || []).join(", ");
  $("#b-threads").value = (info.suggested.threads || []).join(", ");
  $("#b-ctx").value = info.current.ctx_size;
  $("#b-batch").value = "";
  $("#b-fa").value = "";
  previewSweep();
}

async function startBenchmark(path) {
  state.bench = { ...state.bench, path, results: [], pending: "starting…", running: true };
  $("#bench-setup").hidden = true;
  $("#bench-cancel").hidden = false;
  $("#bench-title").textContent = `Tuning ${path.split("/").pop()}`;
  $("#bench-note").textContent = "each configuration is started, timed, then stopped";
  renderBenchRows();
  try {
    const body = { model_path: path, sweep: currentSweep(), repeats: +$("#b-repeats").value || 1 };
    const data = await api("/api/bench/run", { method: "POST", body: JSON.stringify(body) });
    state.bench.runId = data.run_id;
  } catch (err) {
    // 409 means it is serving right now — offer to borrow and give it back
    if (err.status === 409 && confirm(`${err.message}\n\nStop it, tune, and start it again?`)) {
      try {
        const body = { model_path: path, sweep: currentSweep(),
                       repeats: +$("#b-repeats").value || 1, stop_running: true };
        const data = await api("/api/bench/run", { method: "POST", body: JSON.stringify(body) });
        state.bench.runId = data.run_id;
        return;
      } catch (retry) { err.message = retry.message; }
    }
    state.bench.pending = err.message;
    state.bench.running = false;
    $("#bench-cancel").hidden = true;
    renderBenchRows();
  }
}

async function applyBenchmark(result) {
  if (!result) return;
  try {
    const data = await api("/api/bench/apply", {
      method: "POST",
      body: JSON.stringify({ model_path: state.bench.path, result }),
    });
    $("#bench-note").textContent =
      `saved: ${data.params.n_gpu_layers} GPU layers, ${data.params.threads || "auto"} threads, ctx ${data.params.ctx_size}`;
    loadModels();
  } catch (err) {
    alert(err.message);
  }
}

function benchEvent(e) {
  if (e.event === "candidate") {
    state.bench.pending = `running ${e.index}/${state.bench.total || "?"}: ${e.label}`;
  } else if (e.event === "start") {
    state.bench.total = e.total;
    state.bench.pending = `0 of ${e.total} done`;
  } else if (e.event === "result") {
    state.bench.results.push(e);
    state.bench.pending = state.bench.results.length < (state.bench.total || 0)
      ? `${state.bench.results.length} of ${state.bench.total} done` : "";
  } else if (e.event === "done") {
    state.bench.pending = "";
    state.bench.running = false;
    $("#bench-cancel").hidden = true;
    if (!e.best) {
      $("#bench-note").textContent = "no configuration completed";
    } else {
      const score = e.best.generate_tps ? `${e.best.generate_tps} tok/s` : `${e.best.embed_ms} ms`;
      const tied = (e.tied_with || []).length;
      $("#bench-note").textContent = tied
        ? `best: ${e.best.label} at ${score}, but ${tied} other${tied === 1 ? "" : "s"} landed inside its own run-to-run range — treat them as equal`
        : `best: ${e.best.label} at ${score} — press Use to save it`;
    }
    loadModels();
  } else if (e.event === "note") {
    $("#bench-note").textContent = e.message;
  } else if (e.event === "cancelled" || e.event === "error") {
    state.bench.pending = e.message || "cancelled";
    state.bench.running = false;
    $("#bench-cancel").hidden = true;
  }
  renderBenchRows();
}

/* ------------------------------------------------------------- management */

function manageRow(model) {
  const running = model.running_port;
  const badges = [];
  if (running) badges.push(`<span class="badge on">:${running}</span>`);
  if (model.autostart) badges.push('<span class="badge">startup</span>');
  const source = model.repo
    ? `<span class="badge dim-badge" title="${escapeHtml(model.dir)}">${escapeHtml(model.repo)}</span>`
    : `<span class="mpath dim tiny">${escapeHtml(model.dir)}</span>`;
  return `<tr data-path="${escapeHtml(model.path)}">
      <td><div class="mname">${escapeHtml(model.name)}</div>
          <div>${source}</div></td>
      <td>${escapeHtml(model.quant || model.quant_guess || "—")}</td>
      <td>${escapeHtml(model.architecture || "—")}</td>
      <td class="num">${bytes(model.size)}</td>
      <td class="num">${model.n_ctx_train ? model.n_ctx_train.toLocaleString() : "—"}</td>
      <td>${presetCell(model)}</td>
      <td class="num">${benchCell(model)}</td>
      <td>${badges.join(" ") || '<span class="dim tiny">idle</span>'}</td>
      <td class="right nowrap">
        <button class="btn small ghost" data-mtune="${escapeHtml(model.path)}">Tune</button>
        <button class="btn small" data-mstart="${escapeHtml(model.path)}" ${running ? "disabled" : ""}>Start</button>
        <button class="btn small danger" data-mdelete="${escapeHtml(model.path)}"
                data-name="${escapeHtml(model.name)}" data-size="${model.size}">Delete</button>
      </td>
    </tr>`;
}

function renderManage(data) {
  const models = data.models;
  const rows = $("#manage-rows");
  rows.innerHTML = models.length
    ? models.map(manageRow).join("")
    : '<tr><td colspan="9" class="empty">no models found</td></tr>';

  const totalSize = models.reduce((sum, m) => sum + m.size, 0);
  const disks = (data.dir_info || []).filter((d) => d.exists && d.free);
  const seen = new Set();
  const diskText = disks.filter((d) => !seen.has(d.free) && seen.add(d.free))
    .map((d) => `${bytes(d.free)} free`).join(" · ");
  $("#storage-info").innerHTML =
    `<strong>${models.length}</strong> models · <strong>${bytes(totalSize)}</strong> on disk` +
    (diskText ? ` · ${diskText}` : "") +
    `<div class="dim tiny">downloads go to ${escapeHtml(data.download_dir || "")}</div>`;

  rows.querySelectorAll("button[data-mtune]").forEach((button) => {
    button.onclick = () => openBenchmark(button.dataset.mtune);
  });
  rows.querySelectorAll("button[data-mstart]").forEach((button) => {
    button.onclick = () => { selectModel(button.dataset.mstart); $("#btn-start").click(); };
  });
  rows.querySelectorAll("button[data-mdelete]").forEach((button) => {
    button.onclick = async () => {
      const { name, size } = button.dataset;
      if (!confirm(`Delete ${name} (${bytes(+size)})?\n\nThe file is removed from disk — this cannot be undone.`)) return;
      button.disabled = true;
      try {
        await api("/api/models/delete", {
          method: "POST",
          body: JSON.stringify({ path: button.dataset.mdelete, confirm: true }),
        });
        await loadModels();
      } catch (err) {
        alert(err.message);
        button.disabled = false;
      }
    };
  });

  const skipped = data.skipped || [];
  $("#skipped-list").innerHTML = skipped.length
    ? skipped.map((s) => `<div>${escapeHtml(s.name)} <span class="dim">— ${escapeHtml(s.reason)}</span></div>`).join("")
    : '<div class="dim">nothing skipped</div>';
}

async function loadExternal() {
  const data = await api("/api/processes");
  const host = $("#external-list");
  host.innerHTML = data.external.length
    ? data.external.map((p) => `<div class="server">
        <div class="server-head">
          <span class="pill" data-state="starting">external</span>
          <span class="server-name">pid ${p.pid}${p.port ? ` · port ${p.port}` : ""}</span>
          <span class="server-actions">
            <button class="btn small danger" data-kill="${p.pid}">Kill</button>
          </span>
        </div>
        <div class="server-meta dim tiny">${escapeHtml(p.cmdline)}</div>
      </div>`).join("")
    : '<p class="empty">none — every llama-server on this box is managed here</p>';

  host.querySelectorAll("button[data-kill]").forEach((button) => {
    button.onclick = async () => {
      const pid = button.dataset.kill;
      if (!confirm(`Kill llama-server pid ${pid}?\n\nIt was not started by this controller.`)) return;
      button.disabled = true;
      button.textContent = "killing…";
      try {
        await api("/api/processes/kill", { method: "POST", body: JSON.stringify({ pid: +pid }) });
        await loadExternal();
      } catch (err) {
        alert(err.message);
        button.textContent = "Kill";
        button.disabled = false;
      }
    };
  });
}

/* -------------------------------------------------------------- settings */

async function loadSettings() {
  const [config, auth] = await Promise.all([api("/api/config"), api("/api/auth")]);
  state.settings = { config, auth };

  $("#s-auth").checked = auth.enabled;
  $("#s-auth-local").checked = auth.allow_localhost;
  $("#s-token-row").hidden = !auth.enabled;
  $("#s-token").value = auth.has_token ? (authToken() || "stored on the host") : "";

  $("#s-bin").value = config.llama_server_bin;
  $("#s-dirs").value = (config.model_dirs || []).join("\n");
  $("#s-sd-bin").value = config.sd_cli_bin || "";
  $("#s-sd-dir").value = config.sd_model_dir || "";
  $("#s-sd-unload").checked = config.sd_unload_llm !== false;
  $("#s-img-out").value = config.image_output_dir || "";
  $("#s-download-note").textContent = `Downloads are saved to the first directory that is not a cache: ${state.info?.download_dir || "—"}`;
  // never put the token back in the field — only say whether one is held
  $("#s-hf-token").value = "";
  $("#s-hf-token").placeholder = config.has_hf_token ? "stored on the host" : "hf_…";
  $("#s-hf-token").dataset.dirty = "";
  renderPresets(config);

  const d = config.defaults || {};
  $("#s-ngl").value = d.n_gpu_layers;
  $("#s-ctx").value = d.ctx_size;
  $("#s-host").value = d.host;
  $("#s-port").value = d.port;
  $("#s-history").value = config.history_size;
  $("#s-logbuf").value = config.log_buffer_lines;
}

async function saveSettings() {
  const status = $("#s-status");
  status.textContent = "saving…";
  try {
    const config = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({
        llama_server_bin: $("#s-bin").value.trim(),
        model_dirs: $("#s-dirs").value.split("\n").map((s) => s.trim()).filter(Boolean),
        sd_cli_bin: $("#s-sd-bin").value.trim(),
        sd_model_dir: $("#s-sd-dir").value.trim(),
        sd_unload_llm: $("#s-sd-unload").checked,
        image_output_dir: $("#s-img-out").value.trim(),
        history_size: +$("#s-history").value,
        ...($("#s-hf-token").dataset.dirty ? { hf_token: $("#s-hf-token").value.trim() } : {}),
        log_buffer_lines: +$("#s-logbuf").value,
        defaults: {
          ...(state.settings.config.defaults || {}),
          n_gpu_layers: +$("#s-ngl").value,
          ctx_size: +$("#s-ctx").value,
          host: $("#s-host").value.trim(),
          port: +$("#s-port").value,
        },
      }),
    });
    state.settings.config = config;
    state.info.config = config;
    status.textContent = "saved";
    setTimeout(() => { status.textContent = ""; }, 2500);
    loadModels();   // directories may have changed
  } catch (err) {
    status.textContent = err.message;
  }
}

async function saveAuth(extra = {}) {
  const enabled = $("#s-auth").checked;
  try {
    const result = await api("/api/auth", {
      method: "POST",
      body: JSON.stringify({
        enabled,
        allow_localhost: $("#s-auth-local").checked,
        ...extra,
      }),
    });
    $("#s-token-row").hidden = !result.enabled;
    if (result.token) {
      // the only time the server hands it over — keep it so this browser stays in
      localStorage.setItem("llamactl.token", result.token);
      $("#s-token").value = result.token;
      alert(`Token created:\n\n${result.token}\n\nThis browser is set up already. Copy it for any other client — it is also in config.json on the host.`);
    } else if (!result.enabled) {
      $("#s-status").textContent = "access control off";
      setTimeout(() => { $("#s-status").textContent = ""; }, 2500);
    }
  } catch (err) {
    alert(err.message);
    loadSettings();
  }
}

/* ------------------------------------------------------------ field help */

/* Written for someone meeting llama.cpp's flags for the first time: what the
   setting does, and the one thing that surprises people about it. */
const FIELD_HELP = {
  "p-host": "Who can reach this model. 0.0.0.0 lets other machines on your network connect; 127.0.0.1 keeps it on this machine only.",
  "p-port": "The port this model listens on. If it is already taken, the next free one is used automatically.",
  "p-ngl": "How many of the model's layers run on the GPU — 99 means all of them. Large models are much faster this way; very small ones can actually be faster on the CPU, so it is worth trying both.",
  "p-ctx": "How much conversation the model can hold, counted in tokens for the prompt and the reply together. It costs memory: doubling the context doubles the KV cache. 0 means the model's trained maximum, which can be enormous.",
  "p-threads": "CPU threads used while generating. 0 lets llama.cpp decide. Without GPU offload, matching your physical core count usually beats using every hyperthread.",
  "p-parallel": "How many conversations can be served at once. It divides the context rather than multiplying it: 4096 context across 4 slots leaves each slot 1024 tokens.",
  "p-batch": "How many prompt tokens are read at a time. This affects how fast the model reads your input, not how fast it answers. 0 uses the default.",
  "p-fa": "A faster attention implementation that also saves memory on long contexts. Leave it on auto and llama.cpp will use it where the backend supports it.",
  "p-ctk": "Stores the keys smaller than f16, which is how a long context is made to fit: the KV cache is the part that grows with the context, the weights are not. q8_0 roughly halves it and is the safe choice. Below q8_0 the recall of what is far back in the context starts to go.",
  "p-cpumoe": "Where a Mixture-of-Experts model keeps its experts. Off, they follow the GPU layer count like any other weight. On, they stay on the CPU and are read through the memory map, so only the experts a token actually routes to are touched — which is what lets a model far larger than RAM run at all. It runs at the speed of the disk underneath, so it is a way to fit a model, not a way to make one fast.",
  "p-ncpumoe": "Do it for the first N layers only. Use it when all of them is more than you need: the layers left over keep their experts wherever the GPU layer count puts them.",
  "p-warmup": "llama.cpp runs one empty pass at startup so the weights are faulted in and the first real request is not the slow one. On a model bigger than RAM that pass reads the whole file to no purpose, so turn it off there.",
  "p-ctxshift": "What happens when the context fills. Off, the request stops and says so. On, llama.cpp drops the oldest tokens to make room and carries on — note that this is not a summary: the start of the conversation is gone and nothing tells you it went. Leave it off unless you want a session that never ends and do not mind it forgetting where it began.",
  "p-ctv": "The same for the values. Quantising V needs flash attention — set it to on rather than auto if you change this, because a backend that quietly declines leaves you on f16 and the memory you were counting on will not be there.",
  "p-mlock": "Pin the weights in RAM so the system can never swap them out. Only worth it on a machine that has swap and stutters without it.",
  "p-nommap": "Read the whole file into RAM instead of memory-mapping it. Slower to start, but no page-fault pauses later.",
  "p-jinja": "Format messages with the chat template stored inside the model file. Keep this on — chat formatting and tool calling both depend on it.",
  "p-extra": "Any other llama-server flag, passed through as typed. Example: --embedding --pooling mean",
  "p-models-dir": "The folder the router serves. It also picks up models already in the Hugging Face cache.",
  "p-models-max": "How many models stay loaded at the same time. Past this limit the least recently used one is unloaded to make room.",
  "p-autoload": "Load a model the first time a request asks for it. With this off, a request for an unloaded model is refused until you press Load.",

  "img-diffusion": "The transformer that does the denoising — the image model itself. Its size sets almost all of the time per step.",
  "img-llm": "Reads your prompt and turns it into what the diffusion model follows. It has to be the encoder the model was trained against: FLUX.2 Klein 4B wants Qwen3 4B, FLUX.2 dev wants Mistral Small 3.2. A mismatched pair still loads, but the picture stops following the words.",
  "img-vae": "Turns the finished latent into pixels. The small decoder is lighter and is plenty at 512px.",
  "img-steps": "How many denoising passes. Time is nearly linear in this, so it is the strongest speed control here. Distilled checkpoints like Klein are built for 2–4 and gain little above that; below 2 the picture goes soft.",
  "img-cfg": "How hard the model is pushed toward the prompt. Distilled models are trained for 1.0, which is also twice as fast — above 1.0 every step is computed twice, once with the prompt and once without. Raise it only for a model that asks for it.",
  "img-width": "Image width in pixels. Cost grows with the pixel count, and faster than that once attention gets long: 768² takes about twice 512².",
  "img-height": "Image height in pixels. Same cost rule as the width.",
  "img-seed": "Fixes the starting noise. The same seed with the same settings gives the same picture, so change it to get a different one and keep it to tune everything else.",
  "img-sampler": "The solver that walks the image out of the noise. euler is the safe default and what the Klein examples use.",
  "img-scheduler": "How the noise level is spaced across the steps. Match it to the model family — flux2 for FLUX.2 — rather than picking by taste.",
  "img-offload": "Keep the weights in RAM and stream each part to the GPU as it is needed. On a shared-memory GPU this is usually faster overall, not slower: it leaves room for the decoder at the end instead of making it fight the weights for the same memory.",
  "img-tiling": "Decode the picture in tiles so the last step needs far less memory. Slower when you do not need it; the way to rescue a large image that dies at the end.",
  "img-fa": "Flash attention rewrites the attention step to hold less at once. On this Vega 10 it is worth about 13% and changes the numbers slightly, so a fixed seed gives a different picture with it on than off — same quality, not the same image. auto lets sd-cli decide.",
  "img-extra": "Any other sd-cli flag, passed through as typed. Example: --conv-direct off",
  "img-lora-list": "Each ticked LoRA is appended to the prompt as <lora:name:weight>, which is how stable-diffusion.cpp takes them — there is no flag for it. Merging one costs extra memory and a little time on the first step.",
};

function applyFieldHelp(show) {
  for (const [id, text] of Object.entries(FIELD_HELP)) {
    const field = $(`#${id}`);
    const label = field && field.closest("label");
    if (!label) continue;
    label.title = text;  // available on hover whether or not the text is shown
    const existing = label.querySelector(".fieldhelp");
    if (show && !existing) {
      label.insertAdjacentHTML("beforeend", '<span class="fieldhelp"></span>');
      label.querySelector(".fieldhelp").textContent = text;
    } else if (!show && existing) {
      existing.remove();
    }
  }
  $("#btn-help").classList.toggle("on", show);
  $("#img-help")?.classList.toggle("on", show);
}

function toggleFieldHelp() {
  // read the current state from the button, not from storage: on a first visit
  // nothing is stored yet while the help is already showing, and the first
  // click would then appear to do nothing
  const show = !$("#btn-help").classList.contains("on");
  localStorage.setItem("llamactl.help", show ? "on" : "off");
  applyFieldHelp(show);
}

/* ---------------------------------------------------------------- params */

function getParams() {
  return {
    mode: state.mode,
    host: $("#p-host").value.trim() || "0.0.0.0",
    port: +$("#p-port").value,
    models_dir: $("#p-models-dir").value.trim(),
    models_max: +$("#p-models-max").value,
    models_autoload: $("#p-autoload").checked,
    n_gpu_layers: +$("#p-ngl").value,
    ctx_size: +$("#p-ctx").value,
    threads: +$("#p-threads").value,
    parallel: +$("#p-parallel").value,
    batch_size: +$("#p-batch").value,
    flash_attn: $("#p-fa").value,
    cache_type_k: $("#p-ctk").value,
    cache_type_v: $("#p-ctv").value,
    context_shift: $("#p-ctxshift").checked,
    cpu_moe: $("#p-cpumoe").value !== "off",
    n_cpu_moe: $("#p-cpumoe").value === "n"
      ? (parseInt($("#p-ncpumoe").value, 10) || 0) : 0,
    warmup: $("#p-warmup").checked,
    mlock: $("#p-mlock").checked,
    no_mmap: $("#p-nommap").checked,
    jinja: $("#p-jinja").checked,
    extra_args: $("#p-extra").value,
  };
}

function setParams(p) {
  $("#p-host").value = p.host ?? "0.0.0.0";
  $("#p-port").value = p.port ?? 8090;
  if (p.models_dir) $("#p-models-dir").value = p.models_dir;
  $("#p-models-max").value = p.models_max ?? 2;
  $("#p-autoload").checked = p.models_autoload !== false;
  $("#p-ngl").value = p.n_gpu_layers;
  $("#p-ctx").value = p.ctx_size;
  $("#p-threads").value = p.threads;
  $("#p-parallel").value = p.parallel;
  $("#p-batch").value = p.batch_size;
  $("#p-fa").value = p.flash_attn;
  $("#p-ctk").value = p.cache_type_k || "";
  $("#p-ctv").value = p.cache_type_v || "";
  $("#p-ctxshift").checked = !!p.context_shift;
  $("#p-cpumoe").value = p.n_cpu_moe ? "n" : (p.cpu_moe ? "all" : "off");
  $("#p-ncpumoe").value = p.n_cpu_moe || "";
  $("#p-warmup").checked = p.warmup !== false;
  syncCpuMoe();
  $("#p-mlock").checked = p.mlock;
  $("#p-nommap").checked = p.no_mmap;
  $("#p-jinja").checked = p.jinja;
  $("#p-extra").value = p.extra_args || "";
}

function setMode(mode) {
  // extra args belong to the selected model; a router passes its own flags to
  // every model it loads, so carrying them across would break all of them
  if (mode !== state.mode) {
    state.extraArgs = { ...state.extraArgs, [state.mode]: $("#p-extra").value };
    $("#p-extra").value = state.extraArgs[mode] || "";
  }
  state.mode = mode;
  $$(".mode").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $$(".single-only").forEach((el) => el.classList.toggle("hidden", mode !== "single"));
  $$(".router-only").forEach((el) => el.classList.toggle("hidden", mode !== "router"));
  $("#mode-help").textContent = mode === "router"
    ? "One llama-server hosts a whole directory and loads models on demand."
    : "Starts one llama-server per model — run as many as memory allows.";
  renderSharedNote();
  updateStartButton();
  updatePreview();
}

/* In router mode the launch fields are not "this model's settings" — they are
   the [*] section of the preset, which only reaches models that have none of
   their own. Say so, and say who that currently is. */
function renderSharedNote() {
  const note = $("#shared-note");
  if (state.mode !== "router") { note.hidden = true; return; }
  note.hidden = false;

  const dir = $("#p-models-dir").value.trim();
  const running = state.servers.find(
    (s) => s.is_router && s.pid && s.params.models_dir === dir && s.router_models.length);

  let detail;
  if (running) {
    // a router names a local file by its stem and a cached one by repo:quant
    const own = new Set();
    for (const m of state.models.filter((x) => x.has_preset)) {
      own.add(m.name.replace(/\.gguf$/i, ""));
      const quant = m.quant || m.quant_guess;
      if (m.repo && quant) own.add(`${m.repo}:${quant}`);
    }
    const inherit = running.router_models.filter((m) => !own.has(m.id));
    detail = inherit.length
      ? `${inherit.length} of ${running.router_models.length} models use them right now: ${inherit.map((m) => m.id.split("/").pop()).join(", ")}`
      : `every model this router knows has settings of its own, so these are only a fallback for new ones`;
  } else {
    const untuned = state.models.filter((m) => !m.has_preset && m.dir === dir).length;
    detail = `models that have never been started keep these; ${untuned} in this folder have no settings of their own yet`;
  }
  note.innerHTML = `<strong>These are defaults, not this model's settings.</strong>
    They become the <code>[*]</code> section of the router's preset. ${escapeHtml(detail)}`;
}

function updateStartButton() {
  const button = $("#btn-start");
  if (state.mode === "router") {
    button.disabled = !$("#p-models-dir").value.trim();
    button.textContent = "Start router";
  } else {
    button.disabled = !state.selected;
    button.textContent = state.selected ? "Start model" : "Select a model to start";
  }
}

function updatePreview() {
  if (!state.info) return;
  const p = getParams();
  const bin = state.info.config.llama_server_bin;
  let argv;
  if (p.mode === "router") {
    if (!p.models_dir) { $("#cmd-preview").textContent = ""; return; }
    argv = [bin, "--host", p.host, "--port", p.port, "--metrics",
      "--models-dir", p.models_dir, "--models-max", p.models_max,
      p.models_autoload ? "--models-autoload" : "--no-models-autoload"];
    if (!p.extra_args.includes("--models-preset")) {
      argv.push("--models-preset", `router-preset-${p.port}.ini`);
    }
  } else {
    if (!state.selected) { $("#cmd-preview").textContent = ""; return; }
    argv = [bin, "--host", p.host, "--port", p.port, "--metrics",
      "-m", state.selected, "-ngl", p.n_gpu_layers, "-c", p.ctx_size, "-np", p.parallel];
    if (p.threads) argv.push("-t", p.threads);
    if (p.batch_size) argv.push("-b", p.batch_size);
    if (p.flash_attn) argv.push("-fa", p.flash_attn);
    if (p.mlock) argv.push("--mlock");
    if (p.no_mmap) argv.push("--no-mmap");
    argv.push(p.jinja ? "--jinja" : "--no-jinja");
  }
  if (p.extra_args.trim()) argv.push(p.extra_args.trim());
  $("#cmd-preview").textContent = argv.join(" ");
}

/* ------------------------------------------------------------------ logs */

function logLine(record) {
  const time = new Date(record.ts * 1000).toLocaleTimeString();
  let cls = record.stream === "controller" ? "controller" : "";
  if (/error|failed|abort/i.test(record.line)) cls = "err";
  else if (/warn/i.test(record.line)) cls = "warn";
  const tag = record.model ? `<span class="ltag">${escapeHtml(record.model.slice(0, 22))}</span>` : "";
  return `<span class="l ${cls}"><span class="ts">${time}</span>${tag}${escapeHtml(record.line)}</span>`;
}

function logVisible(record) {
  const instance = $("#log-instance").value;
  if (instance && String(record.instance) !== instance) return false;
  const filter = $("#log-filter").value.toLowerCase();
  return !filter || record.line.toLowerCase().includes(filter);
}

function appendLog(record) {
  state.logs.push(record);
  if (state.logs.length > 5000) state.logs.shift();
  if (!logVisible(record)) return;
  const view = $("#log-view");
  const atBottom = view.scrollTop + view.clientHeight >= view.scrollHeight - 40;
  view.insertAdjacentHTML("beforeend", logLine(record));
  if ($("#log-autoscroll").checked && atBottom) view.scrollTop = view.scrollHeight;
}

function renderLogs() {
  const view = $("#log-view");
  view.innerHTML = state.logs.filter(logVisible).map(logLine).join("");
  view.scrollTop = view.scrollHeight;
}

/* ------------------------------------------------------------- websocket */

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  // a browser cannot set headers on a websocket, so the token goes in the query
  const token = authToken();
  const ws = new WebSocket(
    `${proto}://${location.host}/ws${token ? `?token=${encodeURIComponent(token)}` : ""}`);

  ws.onopen = () => $("#ws-dot").classList.add("on");
  ws.onclose = () => {
    $("#ws-dot").classList.remove("on");
    setTimeout(connect, 2000);
  };
  ws.onmessage = (event) => {
    const { type, data } = JSON.parse(event.data);
    if (type === "metrics") {
      renderMetrics(data);
      renderServers(data.servers || []);
      renderDownloads(data.downloads || []);
    } else if (type === "bench") {
      benchEvent(data);
    } else if (type === "image") {
      renderImageJob(data);
    } else if (type === "log") {
      appendLog(data);
    } else if (type === "hello") {
      state.logs = data.logs || [];
      renderLogs();
      renderServers(data.servers || []);
      (data.history || []).forEach((s) => {
        push("cpu", s.cpu.percent);
        push("mem", s.mem.percent);
        (s.gpus || []).forEach((g, i) => {
          if (g.busy !== null && g.busy !== undefined) push(`gpu${i}`, g.busy);
        });
        if (s.process_total && s.process_total.count) push("proc", s.process_total.cpu_percent);
      });
      // draw straight away from the last sample instead of waiting for the next
      // tick — otherwise the cards sit empty for a second on every page load
      const latest = (data.history || []).at(-1);
      if (latest) renderMetrics(latest);
    }
  };
}

/* ----------------------------------------------------- huggingface hub */

function repoRow(repo) {
  return `<div class="repo" data-repo="${escapeHtml(repo.id)}">
      <div class="repo-head">
        <span class="repo-id">${escapeHtml(repo.id)}</span>
        <span class="repo-stats dim tiny">↓ ${repo.downloads.toLocaleString()} · ♥ ${repo.likes}</span>
      </div>
      <div class="repo-files" hidden></div>
    </div>`;
}

function fileRow(repo, file) {
  const disabled = file.is_projector ? "disabled" : "";
  const label = file.is_projector ? "projector" : "Download";
  return `<div class="file-row ${file.is_projector ? "projector" : ""}">
      <span class="fname">${escapeHtml(file.name)}</span>
      <span class="fsize">${bytes(file.size)}</span>
      <button class="btn small" data-repo="${escapeHtml(repo)}" data-path="${escapeHtml(file.path)}" ${disabled}>${label}</button>
    </div>`;
}

async function toggleRepo(card) {
  const box = card.querySelector(".repo-files");
  if (!box.hidden) { box.hidden = true; return; }
  box.hidden = false;
  if (box.dataset.loaded) return;
  box.innerHTML = '<p class="empty">loading files…</p>';
  try {
    const repo = card.dataset.repo;
    const data = await api(`/api/hub/files?repo=${encodeURIComponent(repo)}`);
    box.innerHTML = data.files.length
      ? data.files.map((f) => fileRow(repo, f)).join("")
      : '<p class="empty">no .gguf files in this repo</p>';
    box.dataset.loaded = "1";
    box.querySelectorAll("button[data-path]").forEach((button) => {
      button.onclick = async (event) => {
        event.stopPropagation();
        button.disabled = true;
        button.textContent = "starting…";
        try {
          await api("/api/hub/download", {
            method: "POST",
            body: JSON.stringify({ repo: button.dataset.repo, path: button.dataset.path }),
          });
          button.textContent = "queued";
        } catch (err) {
          button.textContent = "Download";
          button.disabled = false;
          alert(err.message);
        }
      };
    });
  } catch (err) {
    box.innerHTML = `<p class="empty">${escapeHtml(err.message)}</p>`;
  }
}

async function hubSearch(event) {
  event.preventDefault();
  const query = $("#hub-query").value.trim();
  if (!query) return;
  const results = $("#hub-results");
  results.innerHTML = '<p class="empty">searching…</p>';
  try {
    const data = await api(`/api/hub/search?q=${encodeURIComponent(query)}`);
    const rows = data.results;
    // a pasted "org/repo" is offered directly as well as searched for
    if (query.includes("/") && !rows.some((r) => r.id === query)) {
      rows.unshift({ id: query, downloads: 0, likes: 0 });
    }
    results.innerHTML = rows.length ? rows.map(repoRow).join("") : '<p class="empty">nothing found</p>';
    results.querySelectorAll(".repo").forEach((card) => {
      card.querySelector(".repo-head").onclick = () => toggleRepo(card);
    });
    if (rows.length === 1) toggleRepo(results.querySelector(".repo"));
  } catch (err) {
    results.innerHTML = `<p class="empty">${escapeHtml(err.message)}</p>`;
  }
}

function renderDownloads(downloads) {
  const host = $("#hub-downloads");
  if (!downloads.length) { host.innerHTML = ""; return; }

  // a finished download means a new file on disk — refresh the model list once
  const finished = downloads.filter((d) => d.status === "done").map((d) => d.id).join(",");
  if (state.finishedDownloads !== finished) {
    if (state.finishedDownloads !== undefined) loadModels();
    state.finishedDownloads = finished;
  }

  host.innerHTML = downloads.map((d) => {
    const speed = d.status === "downloading" ? ` · ${bytes(d.speed)}/s` : "";
    const eta = d.eta ? ` · ${duration(d.eta)} left` : "";
    const detail = d.status === "error" ? escapeHtml(d.error)
      : `${bytes(d.downloaded)} / ${bytes(d.total)}${speed}${eta}`;
    const action = ["queued", "downloading"].includes(d.status) ? "Cancel" : "Dismiss";
    return `<div class="dl" data-status="${d.status}">
        <div class="dl-head">
          <span class="dl-name">${escapeHtml(d.name)}</span>
          <span class="dim tiny">${escapeHtml(d.repo)}</span>
          <span class="dl-pct">${d.status === "done" ? "done" : d.percent + "%"}</span>
          <button class="btn small ghost" data-cancel="${d.id}">${action}</button>
        </div>
        <div class="bar"><div class="bar-fill" style="width:${d.percent}%"></div></div>
        <div class="dim tiny">${detail}</div>
      </div>`;
  }).join("");

  host.querySelectorAll("button[data-cancel]").forEach((button) => {
    button.onclick = () => api("/api/hub/cancel", {
      method: "POST",
      body: JSON.stringify({ id: +button.dataset.cancel }),
    }).catch((err) => alert(err.message));
  });
}

/* ------------------------------------------------------------------ chat */

async function sendChat(event) {
  event.preventDefault();
  const input = $("#chat-input");
  const text = input.value.trim();
  const instance = $("#chat-instance").value;
  if (!text || !instance) return;
  input.value = "";

  const log = $("#chat-log");
  log.querySelector(".empty")?.remove();
  log.insertAdjacentHTML("beforeend", `<div class="msg user"></div>`);
  log.lastElementChild.textContent = text;
  // reasoning models stream their thinking in a separate field before any answer
  log.insertAdjacentHTML("beforeend",
    `<details class="think" open hidden><summary>thinking…</summary><pre></pre></details>`);
  const think = log.lastElementChild;
  log.insertAdjacentHTML("beforeend", `<div class="msg assistant"></div>`);
  const bubble = log.lastElementChild;
  log.scrollTop = log.scrollHeight;

  const body = { instance: +instance, messages: [{ role: "user", content: text }], max_tokens: 512 };
  const modelSelect = $("#chat-model");
  if (!modelSelect.hidden && modelSelect.value) body.model = modelSelect.value;

  const started = performance.now();
  let chunks = 0;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error((await response.json()).detail || response.statusText);
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n");
      buffer = parts.pop();
      for (const line of parts) {
        if (!line.startsWith("data: ")) continue;
        const payload = line.slice(6).trim();
        if (payload === "[DONE]") continue;
        try {
          const delta = JSON.parse(payload).choices?.[0]?.delta || {};
          if (delta.reasoning_content) {
            think.hidden = false;
            think.querySelector("pre").textContent += delta.reasoning_content;
            chunks++;
          }
          if (delta.content) {
            // the answer has started, so fold the thinking away
            think.open = false;
            think.querySelector("summary").textContent =
              `thought for ${((performance.now() - started) / 1000).toFixed(0)}s`;
            bubble.textContent += delta.content;
            chunks++;
          }
          log.scrollTop = log.scrollHeight;
        } catch { /* partial frame */ }
      }
    }
    const seconds = (performance.now() - started) / 1000;
    $("#chat-stats").textContent = `${chunks} chunks in ${seconds.toFixed(1)}s`;
  } catch (err) {
    bubble.classList.add("err");
    bubble.textContent = `error: ${err.message}`;
  }
}

/* ------------------------------------------------------------------ init */

async function init() {
  state.info = await api("/api/info");
  const system = state.info.system;
  $("#hostname").textContent = system.hostname;
  $("#cpu-model").textContent =
    `${system.cpu_model} · ${system.cpu_count} threads · ${bytes(system.mem_total)}`;
  setParams(state.info.config.defaults);
  if (!$("#p-models-dir").value) $("#p-models-dir").value = state.info.download_dir;

  $("#d-system").innerHTML = Object.entries(system).map(([k, v]) => {
    const text = k === "gpus"
      ? (v.length ? v.map((g) => `${g.vendor} ${g.name} (${g.driver})`).join(", ") : "none")
      : (k === "mem_total" ? bytes(v) : v);
    return `<span class="k">${k}</span><span class="v">${escapeHtml(text)}</span>`;
  }).join("");
  await loadExternal();

  renderAutostart((await api("/api/autostart")).entries);

  const app = state.info.app || {};
  if (app.version) $("#app-version").textContent = `v${app.version} ·`;

  const downloads = await api("/api/hub/downloads");
  $("#hub-dest").textContent = `downloads are saved to ${downloads.dest}`;
  renderDownloads(downloads.downloads);

  await loadModels();
  const last = state.info.config.last_model;
  if (last && state.models.some((m) => m.path === last)) selectModel(last);
  setMode("single");
  applyFieldHelp(localStorage.getItem("llamactl.help") !== "off");
  connect();
}

$("#btn-start").onclick = async () => {
  const button = $("#btn-start");
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Starting…";
  const body = {
    model_path: state.mode === "router" ? "" : state.selected,
    params: getParams(),
  };
  try {
    await api("/api/server/start", { method: "POST", body: JSON.stringify(body) });
    showSection("logs");
  } catch (err) {
    // 507 means it should fit but does not — let the user override knowingly
    if (err.status === 507 && confirm(`${err.message}\n\nStart it anyway?`)) {
      try {
        await api("/api/server/start", {
          method: "POST",
          body: JSON.stringify({ ...body, force: true }),
        });
        showSection("logs");
      } catch (retry) {
        alert(`Failed to start: ${retry.message}`);
      }
    } else if (err.status !== 507) {
      alert(`Failed to start: ${err.message}`);
    }
  } finally {
    button.textContent = label;
    updateStartButton();
  }
};

$("#btn-stop-all").onclick = async () => {
  for (const server of state.servers.filter((s) => s.pid)) {
    await api("/api/server/stop", { method: "POST", body: JSON.stringify({ id: server.id }) })
      .catch((err) => alert(err.message));
  }
};

$("#btn-save-autostart").onclick = async () => {
  const button = $("#btn-save-autostart");
  const running = state.servers.filter((s) => s.pid).length;
  if (!running && !confirm("No servers are running — save an empty startup set?")) return;
  button.disabled = true;
  try {
    const data = await api("/api/autostart", { method: "POST", body: "{}" });
    renderAutostart(data.entries);
    button.textContent = "Saved ✓";
    setTimeout(() => { button.textContent = "Save as startup"; }, 2000);
  } catch (err) {
    alert(err.message);
  } finally {
    button.disabled = false;
  }
};

$("#btn-clear-autostart").onclick = async () => {
  const data = await api("/api/autostart", {
    method: "POST", body: JSON.stringify({ entries: [] }),
  }).catch((err) => { alert(err.message); return null; });
  if (data) renderAutostart(data.entries);
};

$("#btn-rescan").onclick = loadModels;
$("#btn-toggle-dirs").onclick = () => {
  $("#model-dirs").classList.toggle("hidden");
  $("#btn-toggle-dirs").classList.toggle("on", !$("#model-dirs").classList.contains("hidden"));
};
$("#btn-toggle-filter").onclick = () => {
  const input = $("#model-filter");
  const showing = input.classList.toggle("hidden");
  $("#btn-toggle-filter").classList.toggle("on", !showing);
  if (showing) { input.value = ""; renderModels(); } else { input.focus(); }
};
$("#model-filter").oninput = renderModels;
$("#log-filter").oninput = renderLogs;
$("#p-cpumoe").onchange = syncCpuMoe;
$("#log-instance").onchange = renderLogs;
$("#chat-instance").onchange = updateChatModels;
$("#btn-clear-log").onclick = () => { state.logs = []; renderLogs(); };
$("#chat-form").onsubmit = sendChat;
$("#hub-form").onsubmit = hubSearch;
$("#chat-input").onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chat-form").requestSubmit(); }
};
$$(".mode").forEach((button) => { button.onclick = () => setMode(button.dataset.mode); });
$$(".params input, .params select").forEach((el) => {
  el.addEventListener("input", () => { updatePreview(); updateStartButton(); });
});
$("#btn-help").onclick = toggleFieldHelp;
$("#p-models-dir").addEventListener("input", () => renderSharedNote());
$("#s-save").onclick = saveSettings;
$("#bench-close").onclick = () => { $("#bench-panel").hidden = true; };
$("#bench-start").onclick = () => startBenchmark(state.bench.path);
["#b-ngl", "#b-threads", "#b-ctx", "#b-batch", "#b-fa", "#b-repeats"].forEach((sel) => {
  $(sel).addEventListener("input", () => previewSweep());
});
$("#bench-cancel").onclick = () => {
  if (state.bench.runId) {
    api("/api/bench/cancel", { method: "POST", body: JSON.stringify({ run_id: state.bench.runId }) })
      .catch((err) => alert(err.message));
  }
};
$("#s-auth").onchange = () => saveAuth();
$("#s-auth-local").onchange = () => saveAuth();
$("#s-token-rotate").onclick = () => saveAuth({ rotate: true });
$("#s-token-copy").onclick = () => {
  navigator.clipboard.writeText($("#s-token").value)
    .then(() => { $("#s-status").textContent = "token copied"; })
    .catch(() => alert($("#s-token").value));
};
$("#btn-manage-refresh").onclick = () => { loadModels(); loadExternal(); };
function syncCpuMoe() {
  const wrap = $("#p-ncpumoe-wrap");
  if (wrap) wrap.hidden = $("#p-cpumoe").value !== "n";
}

function showSection(name) {
  // aria-current is what a screen reader reads as "you are here"; a class
  // alone leaves the current section conveyed by colour only.
  $$(".nav-item").forEach((t) => {
    if (t.dataset.tab === name) t.setAttribute("aria-current", "page");
    else t.removeAttribute("aria-current");
  });
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  // the content pane scrolls, and a section opened from halfway down another
  // one should start at its own top rather than wherever the last one was
  const pane = document.querySelector(".content");
  if (pane) pane.scrollTop = 0;
  // these two go stale quickly and are cheap, so they refresh on arrival
  if (name === "models") { loadExternal(); loadModels(); loadImages(); }
  if (name === "setup") loadSettings();
  if (name === "images") loadImages();
}

$$(".nav-item").forEach((tab) => {
  tab.onclick = () => showSection(tab.dataset.tab);
});

// Models holds two libraries that have nothing to do with each other — the
// chat models llama.cpp loads, and the parts an image is built from. A
// segmented control is the switch; both halves manage files the same way.
$$(".seg-item").forEach((seg) => {
  seg.onclick = () => {
    const group = seg.closest(".tab-panel");
    group.querySelectorAll(".seg-item").forEach(
      (s) => s.setAttribute("aria-pressed", String(s === seg)));
    group.querySelectorAll(".sub-panel").forEach(
      (p) => p.classList.toggle("active", p.id === `sub-${seg.dataset.sub}`));
    if (seg.dataset.sub === "images") loadImages();
  };
});

$("#imgfiles-refresh").onclick = () => loadImages();

/* The installed-components browser. Every folder sd-cli looks in, what is in
 * it, and the one destructive thing you can do to a file. */
const COMPONENT_LABEL = {
  diffusion_models: "Diffusion models",
  text_encoders: "Text encoders",
  vae: "VAE",
  loras: "LoRAs",
  checkpoints: "Checkpoints",
};

function renderImageFiles(config) {
  const dir = config?.sd_model_dir || "";
  $("#imgfiles-dir").textContent = dir ? `under ${dir}` : "";
  const components = config?.components || {};
  const kinds = Object.keys(COMPONENT_LABEL).filter((k) => k in components);
  if (!kinds.length) {
    $("#imgfiles-list").innerHTML =
      '<p class="empty">Nothing yet. Install a file above, or point the component ' +
      'directory at an existing one in Setup.</p>';
    return;
  }
  $("#imgfiles-list").innerHTML = kinds.map((kind) => {
    const entries = components[kind] || [];
    const rows = entries.length ? entries.map((e) => `
      <div class="file-row">
        <span class="fname">${escapeHtml(e.name)}</span>
        <span class="dim tiny fsize">${weightSize(e.size)}</span>
        <button type="button" class="btn small ghost imgfile-del"
                data-name="${escapeHtml(e.name)}" data-kind="${kind}"
                title="Delete this file">&times;</button>
      </div>`).join("")
      : '<p class="dim tiny">empty</p>';
    return `<div class="drawer-group">
      <div class="drawer-title">${COMPONENT_LABEL[kind]}
        <span class="dim tiny">${entries.length}</span></div>
      ${rows}</div>`;
  }).join("");

  $$(".imgfile-del").forEach((button) => {
    button.onclick = async () => {
      const { name, kind } = button.dataset;
      if (!confirm(`Delete ${name} from ${kind}/?\n\n` +
                   `The file is removed from the host. This cannot be undone.`)) return;
      try {
        await api("/api/images/component/delete",
                  { method: "POST", body: JSON.stringify({ name, kind }) });
        await loadImages();
      } catch (err) {
        alert(`Could not delete ${name}: ${err.message}`);
      }
    };
  });
}

// the two halves of starting a model sit in different sections now, so each
// says where the other is and takes you there
$$("[data-goto]").forEach((link) => {
  link.onclick = () => showSection(link.dataset.goto);
});

/* ------------------------------------------------------------------ images */

const imgState = { refs: [], config: null, job: null, shown: null, gallerySig: null,
                   loraTimer: null, loraJob: null };

function imgOption(entry, selected) {
  const mb = entry.size > 0 ? ` (${(entry.size / 1e9).toFixed(2)} GB)` : "";
  return `<option value="${escapeHtml(entry.path)}"${entry.path === selected ? " selected" : ""}>${escapeHtml(entry.name)}${mb}</option>`;
}

function fillComponents(config) {
  const components = config.components || {};
  const last = config.last || {};
  const slots = [
    ["#img-diffusion", "diffusion_models", last.diffusion_model],
    ["#img-llm", "text_encoders", last.llm],
    ["#img-vae", "vae", last.vae],
  ];
  for (const [sel, key, chosen] of slots) {
    const entries = components[key] || [];
    const blank = key === "diffusion_models" ? "" : `<option value="">— none —</option>`;
    $(sel).innerHTML = blank + entries.map((e) => imgOption(e, chosen)).join("");
    if (!entries.length) $(sel).innerHTML = `<option value="">nothing in ${key}/</option>`;
  }
  renderLoras(components.loras || [], last.loras || []);
}

function renderLoras(entries, chosen) {
  // The section stays on screen with nothing installed, because the upload
  // button lives in it: hiding it would hide the only way to add the first one.
  $("#img-lora-empty").hidden = entries.length > 0;
  const picked = new Map((chosen || []).map((l) => [l.path, l.weight ?? 1]));
  // A model or text encoder dropped in loras/ looks like every other entry
  // here, and applying it fails only once the base model is loaded. The ones
  // with no adapter weights in them are shown, and not offered.
  $("#img-lora-list").innerHTML = entries.map((e) => {
    const bad = e.is_lora === false;
    return `
    <label class="img-lora${bad ? " img-lora-off" : ""}">
      <input type="checkbox" class="img-lora-on" value="${escapeHtml(e.path)}"
             ${picked.has(e.path) && !bad ? "checked" : ""} ${bad ? "disabled" : ""}>
      <span class="img-lora-name">${escapeHtml(e.name)}</span>
      ${bad ? '<span class="tiny lora-bad">not a LoRA — a model or encoder</span>'
            : `<input type="number" class="input img-lora-weight" step="0.05" min="-4" max="4"
             value="${picked.get(e.path) ?? 1}" title="strength">`}
      <span class="dim tiny">${weightSize(e.size)}</span>
      <button type="button" class="btn small ghost img-lora-del"
              data-name="${escapeHtml(e.name)}" title="Delete this file">&times;</button>
    </label>`;
  }).join("");
}

// LoRAs run from tens of megabytes to a gigabyte, so one unit reads badly for
// both ends: a 92 MB adapter shown as 0.09 GB tells the eye nothing.
function weightSize(bytes) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(2)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

function installKind() {
  return $("#img-get-kind").value || "loras";
}

async function refreshLoraList() {
  const config = await api("/api/images/config");
  imgState.config = config;
  renderImageFiles(config);
  // The destination can be any component folder, so a fetch may have added a
  // text encoder or a VAE: refill those too, keeping what is selected now
  // rather than snapping every dropdown back to the saved preset.
  const keep = { "#img-diffusion": null, "#img-llm": null, "#img-vae": null };
  for (const sel of Object.keys(keep)) keep[sel] = $(sel).value;
  const components = config.components || {};
  for (const [sel, key] of [["#img-diffusion", "diffusion_models"],
                            ["#img-llm", "text_encoders"], ["#img-vae", "vae"]]) {
    const entries = components[key] || [];
    if (!entries.length) continue;
    const blank = key === "diffusion_models" ? "" : `<option value="">— none —</option>`;
    $(sel).innerHTML = blank + entries.map((e) => imgOption(e, keep[sel])).join("");
  }
  renderLoras(components.loras || [], lorasFromForm());
}

async function searchComponents(query) {
  loraNote(`Searching Hugging Face for “${query}”…`, "dim");
  let found;
  try {
    found = await api(`/api/images/component/search?q=${encodeURIComponent(query)}`
                      + `&kind=${encodeURIComponent(installKind())}`);
  } catch (err) {
    return loraNote(err.message, "lora-bad");
  }
  const hits = found.results || [];
  if (!hits.length) {
    return loraNote(`Nothing on Hugging Face matches “${query}” for ` +
                    `${installKind()}/. Try other words, or paste a link.`, "lora-bad");
  }
  const pick = $("#img-lora-pick");
  pick.innerHTML = `<p class="dim tiny">${hits.length} repo${hits.length > 1 ? "s" : ""} ` +
    `for “${escapeHtml(query)}” — pick one to see the files in it:</p>` +
    hits.map((r) => `
      <button type="button" class="btn small ghost img-lora-one" data-repo="${escapeHtml(r.id)}"
              data-path="">${escapeHtml(r.id)} · ${downloadCount(r.downloads)}</button>`).join("");
  pick.hidden = false;
  $("#img-lora-status").hidden = true;
}

// Download counts are the only ranking signal shown, so they need to stay
// readable at both ends: 5 downloads and 13 million.
function downloadCount(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M ↓`;
  if (n >= 1e3) return `${Math.round(n / 1e3)}k ↓`;
  return `${n || 0} ↓`;
}

function loraNote(text, kind) {
  const note = $("#img-lora-status");
  note.hidden = false;
  note.className = `tiny ${kind}`;
  note.textContent = text;
}

async function resolveLoraUrl() {
  const url = $("#img-lora-url").value.trim();
  if (!url) return;
  const pick = $("#img-lora-pick");
  pick.hidden = true;
  pick.innerHTML = "";
  // A link or an owner/name always has a slash in it; anything else is a name
  // to look up, so the box takes both and the user picks neither.
  if (!url.includes("/")) return searchComponents(url);
  loraNote("Looking it up…", "dim");
  let found;
  try {
    found = await api(`/api/images/component/resolve?url=${encodeURIComponent(url)}`
                      + `&kind=${encodeURIComponent(installKind())}`);
  } catch (err) {
    return loraNote(err.message, "lora-bad");
  }
  if (found.gated) {
    return loraNote(`${found.repo} is gated: accept its licence on Hugging Face, then` +
                    ` put a read token in Settings. Its file list is public, the files are not.`,
                    "lora-bad");
  }
  if (found.files.length === 1) return startLoraFetch(found.repo, found.files[0].path);
  // Several candidates: the size is what tells them apart, and it is also what
  // stops a base model being installed as a LoRA by mistake.
  pick.hidden = false;
  pick.innerHTML =
    `<p class="dim tiny">${escapeHtml(found.repo)} holds ${found.files.length} weight files:</p>` +
    found.files.map((f) => `
      <button type="button" class="btn small ghost img-lora-one" data-repo="${escapeHtml(found.repo)}"
              data-path="${escapeHtml(f.path)}" ${f.installed ? "disabled" : ""}>
        ${escapeHtml(f.name)} · ${weightSize(f.size)}${f.installed ? " · installed" : ""}
      </button>`).join("");
  $("#img-lora-status").hidden = true;
}

async function startLoraFetch(repo, path) {
  $("#img-lora-pick").hidden = true;
  loraNote(`Fetching ${path.split("/").pop()}…`, "dim");
  let job;
  try {
    job = await api("/api/images/component/fetch", {
      method: "POST",
      body: JSON.stringify({ repo, path, kind: installKind() }),
    });
  } catch (err) {
    return loraNote(err.message, "lora-bad");
  }
  imgState.loraJob = job.id;            // what the Stop button cancels
  $("#img-lora-stop").hidden = false;
  clearInterval(imgState.loraTimer);
  imgState.loraTimer = setInterval(pollLoraDownload, 1000);
}

async function pollLoraDownload() {
  let state;
  try {
    state = await api(`/api/images/component/downloads?kind=${encodeURIComponent(installKind())}`);
  } catch {
    return;            // a blip in the poll is not worth tearing the fetch down
  }
  const job = (state.downloads || [])[0];
  if (!job) return;
  if (job.status === "queued" || job.status === "downloading") {
    loraNote(`${job.name} — ${weightSize(job.downloaded)} of ${weightSize(job.total)}` +
             ` (${job.percent}%)`, "dim");
    return;
  }
  clearInterval(imgState.loraTimer);
  imgState.loraJob = null;
  $("#img-lora-stop").hidden = true;
  if (job.status !== "done") {
    return loraNote(`${job.name}: ${job.error || job.status}`, "lora-bad");
  }
  loraNote(`${job.name} installed into ${installKind()}/.`, "lora-ok");
  $("#img-lora-url").value = "";
  await refreshLoraList();
}

// Deleting a component the panel is currently using: the dropdown keeps the
// full path, which is also what names the file to the endpoint.
$$(".img-del").forEach((button) => {
  button.onclick = async () => {
    const select = $(`#${button.dataset.for}`);
    const path = select.value;
    if (!path) return loraNote("Nothing selected in that list.", "lora-bad");
    const name = path.split("/").pop();
    if (!confirm(`Delete ${name} from ${button.dataset.kind}/?\n\n` +
                 `The file is removed from the host. This cannot be undone.`)) return;
    try {
      await api("/api/images/component/delete", {
        method: "POST",
        body: JSON.stringify({ name, kind: button.dataset.kind }),
      });
      await refreshLoraList();
      loraNote(`${name} deleted.`, "lora-ok");
    } catch (err) {
      loraNote(err.message, "lora-bad");
    }
  };
});

// ---- stop a download that is already running --------------------------
$("#img-lora-stop").onclick = async () => {
  const id = imgState.loraJob;
  if (!id) return;
  try {
    await api("/api/images/component/cancel", { method: "POST", body: JSON.stringify({ id }) });
  } catch (err) {
    return loraNote(err.message, "lora-bad");
  }
  clearInterval(imgState.loraTimer);
  imgState.loraJob = null;
  $("#img-lora-stop").hidden = true;
  loraNote("Download stopped.", "dim");
  refreshLoraList();
};

/* ------------------------------------------------------- API presets */

// The note under the Generate row doubles as the status line for saving a
// preset; it is reset by the next status tick, which is what we want.
function imgNote(text) { $("#img-note").textContent = text; }

function presetNote(text, kind) {
  const note = $("#preset-status");
  note.hidden = false;
  note.className = `tiny ${kind}`;
  note.textContent = text;
}

function renderPresets(config) {
  const presets = config.api_presets || {};
  const chosen = config.api_default_preset || "";
  const names = Object.keys(presets).sort();
  $("#preset-empty").hidden = names.length > 0;
  // The radio column needs saying out loud: on its own it is two unlabelled
  // circles, and the word "default" on the chosen row reads as a status badge
  // rather than as the control that sets it.
  const head = names.length
    ? `<p class="preset-head dim tiny">Tick one to make it the default:</p>` : "";
  $("#preset-list").innerHTML = head + names.map((name) => {
    const p = presets[name];
    const model = (p.model || "—").split("/").pop();
    const size = p.width && p.height ? `${p.width}×${p.height}` : "";
    const bits = [model, size, p.steps ? `${p.steps} steps` : ""].filter(Boolean);
    const is = name === chosen;
    return `
    <div class="preset-row${is ? " preset-is-default" : ""}">
      <label class="preset-choose">
        <input type="radio" name="preset-default" value="${escapeHtml(name)}"
               ${is ? "checked" : ""}>
        <span>
          <span class="preset-name">${escapeHtml(name)}</span>
          ${is ? '<span class="preset-default">default</span>' : ""}
          <br>
          <span class="preset-sub">${escapeHtml(bits.join(" · "))}</span>
        </span>
      </label>
      <button type="button" class="btn small ghost preset-del" data-name="${escapeHtml(name)}"
              aria-label="Delete the preset ${escapeHtml(name)}">&times;</button>
    </div>`;
  }).join("");
}

async function savePresets(presets, chosen, said) {
  try {
    const config = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({ api_presets: presets, api_default_preset: chosen }),
    });
    state.settings.config = config;
    state.info.config = config;
    renderPresets(config);
    presetNote(said, "lora-ok");
  } catch (err) {
    presetNote(err.message, "lora-bad");
  }
}

$("#preset-list").onclick = async (event) => {
  const config = state.settings?.config || {};
  const presets = { ...(config.api_presets || {}) };
  const kill = event.target.closest(".preset-del");
  if (kill) {
    const name = kill.dataset.name;
    if (!confirm(`Delete the preset ${name}?\n\nCallers naming it will fall back ` +
                 `to the default. No files are removed.`)) return;
    delete presets[name];
    const chosen = config.api_default_preset === name ? "" : config.api_default_preset;
    return savePresets(presets, chosen, `${name} deleted.`);
  }
  const radio = event.target.closest('input[name="preset-default"]');
  if (radio) await savePresets(presets, radio.value, `${radio.value} is the default.`);
};

// The Images form is where a setup is actually tuned, so that is where it is
// captured: retyping twenty fields into Settings would be the real work.
// Generating no longer writes this: trying a prompt should not change what the
// next API caller gets for the same model. Saving is this button and nothing else.
$("#img-help").onclick = toggleFieldHelp;

$("#img-save-defaults").onclick = async () => {
  const form = imageParamsFromForm();
  if (!form.diffusion_model && !form.checkpoint) {
    return imgNote("Pick a model first.");
  }
  try {
    const res = await api("/api/images/defaults", {
      method: "POST",
      body: JSON.stringify({ params: form }),
    });
    const name = res.model.split("/").pop();
    imgNote(`Saved as the default for ${name}. The prompt and seed were not saved.`);
  } catch (err) {
    imgNote(err.message || "could not save the defaults");
  }
};

$("#img-save-preset").onclick = async () => {
  const chosenModel = $("#img-diffusion").value;
  if (!chosenModel) return imgNote("Pick a diffusion model first.");
  const suggestion = chosenModel.split("/").pop().replace(/\.[^.]+$/, "");
  const name = (prompt("Name this preset — API callers put it in `model`:",
                       suggestion) || "").trim();
  if (!name) return;
  const form = imageParamsFromForm();
  const preset = {
    model: chosenModel, llm: form.llm, vae: form.vae,
    width: form.width, height: form.height, steps: form.steps,
    cfg_scale: form.cfg_scale, sampling_method: form.sampling_method,
    scheduler: form.scheduler, offload_to_cpu: form.offload_to_cpu,
    flash_attn: form.flash_attn, vae_tiling: form.vae_tiling,
    extra_args: form.extra_args, loras: form.loras,
  };
  const config = state.settings?.config || state.info?.config || {};
  const presets = { ...(config.api_presets || {}), [name]: preset };
  const chosen = config.api_default_preset || name;   // the first one becomes default
  try {
    const saved = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({ api_presets: presets, api_default_preset: chosen }),
    });
    state.settings = state.settings || {};
    state.settings.config = saved;
    if (state.info) state.info.config = saved;
    imgNote(`Saved as “${name}” — callers can ask for it by that name.`);
  } catch (err) {
    imgNote(err.message);
  }
};

$("#s-hf-token").oninput = (event) => { event.target.dataset.dirty = "1"; };

$("#img-lora-list").onclick = async (event) => {
  const button = event.target.closest(".img-lora-del");
  if (!button) return;
  // inside a <label>, so a click would otherwise toggle the checkbox too
  event.preventDefault();
  const name = button.dataset.name;
  if (!confirm(`Delete ${name} from loras/?\n\nThe file is removed from the host. ` +
               `This cannot be undone.`)) return;
  try {
    await api("/api/images/component/delete",
                { method: "POST", body: JSON.stringify({ name, kind: "loras" }) });
    await refreshLoraList();
    loraNote(`${name} deleted.`, "lora-ok");
  } catch (err) {
    loraNote(err.message, "lora-bad");
  }
};

$("#img-lora-fetch").onclick = resolveLoraUrl;
$("#img-lora-url").onkeydown = (event) => {
  if (event.key === "Enter") { event.preventDefault(); resolveLoraUrl(); }
};
$("#img-lora-pick").onclick = (event) => {
  const button = event.target.closest(".img-lora-one");
  if (!button) return;
  // a search hit names a repo and no file yet: show what is in it first
  if (!button.dataset.path) {
    $("#img-lora-url").value = button.dataset.repo;
    return resolveLoraUrl();
  }
  startLoraFetch(button.dataset.repo, button.dataset.path);
};

$("#img-lora-input").onchange = async (event) => {
  const file = event.target.files?.[0];
  event.target.value = "";           // so picking the same file again still fires
  if (!file) return;
  const note = $("#img-lora-status");
  note.hidden = false;
  note.className = "tiny dim";
  note.textContent = `Uploading ${file.name} (${weightSize(file.size)})…`;
  try {
    // sent as raw bytes: a data URL would hold the whole adapter, a third
    // larger again, in the browser's memory before any of it left
    await api(`/api/images/component/upload?name=${encodeURIComponent(file.name)}`
              + `&kind=${encodeURIComponent(installKind())}`, {
      method: "POST",
      body: file,
      headers: { "content-type": "application/octet-stream" },
    });
    note.className = "tiny lora-ok";
    note.textContent = `${file.name} installed.`;
    await refreshLoraList();
  } catch (err) {
    note.className = "tiny lora-bad";
    note.textContent = `Could not install ${file.name}: ${err.message}`;
  }
};

function lorasFromForm() {
  return [...document.querySelectorAll(".img-lora")]
    .filter((row) => row.querySelector(".img-lora-on").checked)
    .map((row) => ({
      path: row.querySelector(".img-lora-on").value,
      weight: +row.querySelector(".img-lora-weight").value || 0,
    }));
}

function applyImageParams(p) {
  if (!p) return;
  $("#img-prompt").value = p.prompt ?? "";
  $("#img-steps").value = p.steps ?? 3;
  $("#img-width").value = p.width ?? 512;
  $("#img-height").value = p.height ?? 512;
  $("#img-cfg").value = p.cfg_scale ?? 1.0;
  $("#img-seed").value = p.seed ?? 42;
  $("#img-sampler").value = p.sampling_method || "euler";
  $("#img-scheduler").value = p.scheduler || "flux2";
  $("#img-offload").checked = p.offload_to_cpu !== false;
  $("#img-fa").value = p.flash_attn || "auto";
  $("#img-tiling").checked = !!p.vae_tiling;
  $("#img-extra").value = p.extra_args || "";
  if (imgState.config) {
    renderLoras(imgState.config.components?.loras || [], p.loras || []);
  }
}

// Switching model must not take the prompt with it. These are the fields a
// model's saved default is allowed to touch — the same split the server keeps,
// since a default that moved the prompt would discard work already typed.
function applyImageSettings(p) {
  if (!p) return;
  if (p.llm) $("#img-llm").value = p.llm;
  if (p.vae) $("#img-vae").value = p.vae;
  if (p.width) $("#img-width").value = p.width;
  if (p.height) $("#img-height").value = p.height;
  if (p.steps) $("#img-steps").value = p.steps;
  if (p.cfg_scale !== undefined) $("#img-cfg").value = p.cfg_scale;
  if (p.sampling_method) $("#img-sampler").value = p.sampling_method;
  if (p.scheduler) $("#img-scheduler").value = p.scheduler;
  if (p.offload_to_cpu !== undefined) $("#img-offload").checked = p.offload_to_cpu !== false;
  if (p.flash_attn) $("#img-fa").value = p.flash_attn;
  if (p.vae_tiling !== undefined) $("#img-tiling").checked = !!p.vae_tiling;
  if (p.extra_args !== undefined) $("#img-extra").value = p.extra_args || "";
}

async function loadImages() {
  const config = await api("/api/images/config");
  imgState.config = config;
  renderImageFiles(config);
  $("#img-disabled").hidden = config.enabled;
  $("#img-body").hidden = !config.enabled;
  if (!config.enabled) {
    $("#img-disabled").innerHTML =
      `Image generation is off: ${escapeHtml(config.reason)}.<br>` +
      `Point Settings → Image generation at a <code>sd-cli</code> from ` +
      `stable-diffusion.cpp to switch this tab on.`;
    return;
  }
  fillComponents(config);
  applyImageParams(config.last && Object.keys(config.last).length ? config.last : config.defaults);
  $("#img-note").textContent = `saving to ${config.output_dir}`;
  renderRefs();
  await refreshImageJobs();
}

// A diffusion model remembers its own settings, the way chat models do
$("#img-diffusion").onchange = () => {
  const preset = (imgState.config?.presets || {})[$("#img-diffusion").value];
  if (preset) applyImageSettings(preset);
};

function renderRefs() {
  const list = $("#img-ref-list");
  if (!imgState.refs.length) {
    list.innerHTML = `<p class="dim tiny">None — the image starts from noise.</p>`;
    return;
  }
  list.innerHTML = imgState.refs.map((ref, i) => `
    <span class="ref-chip">
      <img src="${escapeHtml(ref.preview)}" alt="">
      <span>${escapeHtml(ref.name)}</span>
      <button type="button" class="ref-x" data-ref="${i}" title="Remove">×</button>
    </span>`).join("");
  $$(".ref-x").forEach((btn) => {
    btn.onclick = () => { imgState.refs.splice(+btn.dataset.ref, 1); renderRefs(); };
  });
}

$("#img-ref-input").onchange = async (event) => {
  const files = [...(event.target.files || [])];
  event.target.value = "";
  for (const file of files) {
    try {
      const data = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("could not read the file"));
        reader.readAsDataURL(file);
      });
      const saved = await api("/api/images/upload", {
        method: "POST",
        body: JSON.stringify({ name: file.name, data }),
      });
      imgState.refs.push({ path: saved.path, name: file.name, preview: data });
      renderRefs();
    } catch (err) {
      alert(`${file.name}: ${err.message}`);
    }
  }
};

function imageParamsFromForm() {
  return {
    diffusion_model: $("#img-diffusion").value,
    llm: $("#img-llm").value,
    vae: $("#img-vae").value,
    prompt: $("#img-prompt").value,
    ref_images: imgState.refs.map((r) => r.path),
    loras: lorasFromForm(),
    width: +$("#img-width").value,
    height: +$("#img-height").value,
    steps: +$("#img-steps").value,
    cfg_scale: +$("#img-cfg").value,
    seed: +$("#img-seed").value,
    sampling_method: $("#img-sampler").value,
    scheduler: $("#img-scheduler").value,
    offload_to_cpu: $("#img-offload").checked,
    flash_attn: $("#img-fa").value,
    vae_tiling: $("#img-tiling").checked,
    extra_args: $("#img-extra").value,
  };
}

function openShot(name) {
  $("#img-modal-img").src = `/api/images/file/${encodeURIComponent(name)}`;
  $("#img-modal-name").textContent = name;
  $("#img-modal").showModal();
}

function closeShot() {
  $("#img-modal").close();
  $("#img-modal-img").removeAttribute("src");   // stop it decoding while hidden
}

$("#img-modal-x").onclick = closeShot;
$("#img-modal").onclick = (e) => {
  // clicking the backdrop lands on the dialog itself, never on its children
  if (e.target === $("#img-modal")) closeShot();
};
$("#img-modal").addEventListener("close", () => $("#img-modal-img").removeAttribute("src"));

function renderImageJob(job) {
  imgState.job = job;
  const running = job && (job.status === "running" || job.status === "queued");
  $("#img-progress").hidden = !job;
  $("#img-generate").disabled = !!running;
  $("#img-cancel").hidden = !running;
  if (!job) return;

  $("#img-bar").style.width = `${job.percent}%`;
  $("#img-command").textContent = job.command || "";

  const bits = [];
  if (running) {
    bits.push(`step ${job.step}/${job.total_steps}`);
    if (job.secs_per_step) bits.push(`${job.secs_per_step}s/step`);
    if (job.eta) bits.push(`about ${job.eta}s left`);
  } else {
    bits.push(job.status);
    if (job.elapsed) bits.push(`${job.elapsed}s`);
    const s = job.stages || {};
    const parts = [];
    if (s.encode_prompt) parts.push(`prompt ${s.encode_prompt}s`);
    if (s.sample) parts.push(`sampling ${s.sample}s`);
    if (s.vae_decode) parts.push(`decode ${s.vae_decode}s`);
    if (parts.length) bits.push(parts.join(" · "));
  }
  if (job.error) bits.push(job.error);
  $("#img-progress-text").textContent = bits.join(" — ");

  // Rebuilding this on every websocket tick re-downloads the picture and
  // swaps the element out from under the browser, which reads as a flicker.
  // The filename is unique per generation, so the only thing worth watching
  // is whether it changed.
  if (job.status === "done" && job.output && imgState.shown !== job.output) {
    imgState.shown = job.output;
    const url = `/api/images/file/${encodeURIComponent(job.output)}`;
    $("#img-preview").innerHTML =
      `<button class="shot-open" data-shot="${escapeHtml(job.output)}"><img src="${url}" alt=""></button>`;
    refreshImageJobs();   // safe: only reached once per finished picture
  }
}

async function refreshImageJobs() {
  const data = await api("/api/images/jobs");
  const latest = (data.jobs || [])[0];
  if (latest) renderImageJob(latest);
  const gallery = data.gallery || [];
  const signature = gallery.map((g) => g.name).join("\u0000");
  if (signature === imgState.gallerySig) return;   // same pictures, leave the DOM alone
  imgState.gallerySig = signature;
  $("#img-gallery").innerHTML = gallery.length
    ? gallery.map((g) => `
        <figure class="shot">
          <button class="shot-open" data-shot="${escapeHtml(g.name)}">
            <img loading="lazy" src="/api/images/file/${encodeURIComponent(g.name)}" alt="">
          </button>
          <button class="shot-x" data-del="${escapeHtml(g.name)}"
                  title="Delete this image" aria-label="Delete ${escapeHtml(g.name)}">&times;</button>
          <figcaption class="tiny dim">${escapeHtml(g.name)}</figcaption>
        </figure>`).join("")
    : `<p class="empty">No images yet.</p>`;

}

// One delegated listener, so tiles drawn later are live without rewiring and
// an early return from refreshImageJobs can never leave a dead button behind.
$("#tab-images").addEventListener("click", async (e) => {
  const open = e.target.closest(".shot-open");
  if (open) return openShot(open.dataset.shot);

  const del = e.target.closest(".shot-x");
  if (!del) return;
  const name = del.dataset.del;
  // removing the file cannot be undone, so the browser asks first
  if (!confirm(`Delete ${name}? This removes the file from disk.`)) return;
  del.disabled = true;
  try {
    await api("/api/images/delete", { method: "POST", body: JSON.stringify({ name }) });
    if (imgState.shown === name) {        // the preview was showing it
      imgState.shown = null;
      $("#img-preview").innerHTML = "";
    }
    if ($("#img-modal").open && $("#img-modal-name").textContent === name) closeShot();
    imgState.gallerySig = null;           // force the list to redraw
    await refreshImageJobs();
  } catch (err) {
    del.disabled = false;
    alert(`Could not delete ${name}: ${err.message}`);
  }
});

$("#img-form").onsubmit = async (event) => {
  event.preventDefault();
  $("#img-generate").disabled = true;
  try {
    const job = await api("/api/images/generate", {
      method: "POST",
      body: JSON.stringify({ params: imageParamsFromForm() }),
    });
    renderImageJob(job);
  } catch (err) {
    $("#img-generate").disabled = false;
    alert(err.message);
  }
};

$("#img-cancel").onclick = async () => {
  try { await api("/api/images/cancel", { method: "POST", body: "{}" }); }
  catch (err) { alert(err.message); }
};

$("#img-refresh").onclick = () => refreshImageJobs();
window.addEventListener("resize", () => {
  const colors = { cpu: paint("--accent", "#58a6ff"), mem: paint("--green", "#3fb950"),
                   proc: paint("--orange", "#d29922") };
  $$("canvas.spark").forEach((canvas) => {
    const key = canvas.dataset.series;
    const gpuIndex = key.startsWith("gpu") ? +key.slice(3) : null;
    const color = gpuIndex === null ? colors[key] : gpuColor(gpuIndex);
    drawSpark(canvas, state.series[key] || [], color, key === "proc" ? null : 100);
  });
});

init().catch((err) => alert(`init failed: ${err.message}`));

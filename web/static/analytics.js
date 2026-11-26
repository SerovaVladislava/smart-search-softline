const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const link = (q) => `<a href="/?q=${encodeURIComponent(q)}" style="color:var(--blue)">${esc(q)}</a>`;
const empty = (cols, text = "Пока нет данных — выполните несколько поисков") => `<tr><td colspan="${cols}" style="color:var(--muted)">${text}</td></tr>`;

async function load() {
  const r = await fetch("/api/analytics").then((r) => r.json());
  $("#kpis").innerHTML = [
    ["Всего запросов", r.total.toLocaleString("ru-RU"), "в журнале поиска"],
    ["Без точного результата", r.weak_share + "%", `${r.weak} запросов`],
    ["Исправлено автоматически", r.corrected_share + "%", "опечатки, раскладка, жаргон"],
    ["Поиски с кликом", r.ctr + "%", `${r.clicks} кликов всего`],
    ["Среднее время ответа", r.avg_ms + " мс", "на сервере"],
  ].map(([l, v, d]) => `<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");

  if (r.by_day.length) {
    const max = Math.max(...r.by_day.map((d) => d.n));
    $("#byday").innerHTML = `<div class="colchart">${r.by_day.map((d) => `
      <div class="c"><div class="tip">${esc(d.day)}: ${d.n} запросов, без результата ${d.weak} (${Math.round(100 * d.weak / d.n)}%)</div>
      <div class="b" style="height:${Math.max(2, 100 * d.n / max)}%"></div></div>`).join("")}</div>
      <div class="colaxis">${r.by_day.map((d) => `<span>${esc(d.day.slice(8, 10))}.${esc(d.day.slice(5, 7))}</span>`).join("")}</div>`;
  } else $("#byday").innerHTML = `<p class="hint">Пока нет данных</p>`;

  const imax = Math.max(1, ...r.intents.map((i) => i.n));
  $("#intents").innerHTML = r.intents.length ? r.intents.map((i) => `
    <div class="bar-row"><div><div class="lbl">${esc(i.intent)}</div><div class="bar-track"><div class="bar-fill" style="width:${100 * i.n / imax}%"></div></div></div>
    <div class="num" style="text-align:right;font-weight:600">${i.n}</div></div>`).join("") : `<p class="hint">Пока нет данных</p>`;

  $("#top").innerHTML = `<tr><th>Запрос</th><th style="text-align:right">Раз</th><th style="text-align:right">Слабых</th></tr>` +
    (r.top.length ? r.top.map((t) => `<tr><td>${link(t.query)}</td><td class="num">${t.n}</td><td class="num">${t.weak_share}%</td></tr>`).join("") : empty(3));
  $("#gaps").innerHTML = `<tr><th>Запрос</th><th style="text-align:right">Раз</th><th style="text-align:right">Последний</th></tr>` +
    (r.gaps.length ? r.gaps.map((g) => `<tr><td>${link(g.query)}</td><td class="num">${g.n}</td><td class="num">${esc(g.last)}</td></tr>`).join("") : empty(3, "Пробелов не найдено"));
  $("#fixes").innerHTML = `<tr><th>Ввели</th><th>Поняли как</th></tr>` +
    (r.fixes.length ? r.fixes.map((f) => `<tr><td>${link(f.query)}</td><td>${f.changes.map((c) => `${esc(c.from)} → <b>${esc(c.to)}</b>`).join("<br>")}</td></tr>`).join("") : empty(2));
  $("#clicked").innerHTML = `<tr><th>Товар</th><th style="text-align:right">Кликов</th></tr>` +
    (r.top_clicked.length ? r.top_clicked.map((c) => `<tr><td>${esc(c.title)}</td><td class="num">${c.n}</td></tr>`).join("") : empty(2));
}

async function runEval() {
  const btn = $("#runEval");
  btn.disabled = true; btn.textContent = "Проверяю…";
  const r = await fetch("/api/eval").then((r) => r.json());
  btn.disabled = false; btn.textContent = "Запустить снова";
  const pct = (x) => Math.round(100 * x) + "%";
  $("#eval").innerHTML = `
    <div class="kpis" style="grid-template-columns:repeat(5,1fr);margin:0 0 16px">
      <div class="kpi" style="background:var(--bg)"><div class="l">Hit@1 (выборка заказчика)</div><div class="v">${pct(r.hit1)}</div><div class="d">целевой товар на 1-м месте</div></div>
      <div class="kpi" style="background:var(--bg)"><div class="l">Hit@4</div><div class="v">${pct(r.hit4)}</div><div class="d">цель среди первых 4 товаров</div></div>
      <div class="kpi" style="background:var(--bg)"><div class="l">Ответов с ≥ 4 товарами</div><div class="v">${pct(r.min4)}</div><div class="d">требование ТЗ</div></div>
      <div class="kpi" style="background:var(--bg)"><div class="l">Проверки из ТЗ</div><div class="v">${pct(r.extra_ok)}</div><div class="d">жаргон, опечатки, намерение</div></div>
      <div class="kpi" style="background:var(--bg)"><div class="l">Описательные, контрольный набор</div><div class="v">${pct(r.holdout_ok)}</div><div class="d">нейросеть ${r.semantic ? "включена" : "выключена"}</div></div>
    </div>
    <div class="cols2" style="margin:0">
      <table class="t"><tr><th>Запрос заказчика</th><th>Первый товар</th><th style="text-align:right">Место цели</th></tr>
        ${r.gold.map((g) => `<tr><td>${link(g.query)}</td><td>${esc(g.top)}</td><td class="num"><span class="ok-dot ${g.rank === 1 ? "y" : "n"}">${g.rank ?? "—"}</span></td></tr>`).join("")}</table>
      <table class="t"><tr><th>Запрос</th><th>Ожидание → первый товар</th><th style="text-align:right">Итог</th></tr>
        ${[...r.extra, ...r.descriptive, ...r.descriptive_more, ...r.holdout].map((e) => `<tr><td>${link(e.query)}</td><td><span style="color:var(--muted)">${esc(e.expect)} →</span> ${esc(e.top)}</td><td class="num"><span class="ok-dot ${e.ok ? "y" : "n"}">${e.ok ? "да" : "нет"}</span></td></tr>`).join("")}</table>
    </div>`;
}

$("#refresh").onclick = load;
$("#runEval").onclick = runEval;
load();

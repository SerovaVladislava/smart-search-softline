// Клиент умного поиска: подсказки при вводе, выдача, допродажа, логирование кликов
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const rub = (v) => Math.round(v).toLocaleString("ru-RU") + " ₽";
const EXAMPLES = ["сервер", "ПО для сервера", "антивирь для офиса", "винда 11 про", "астра линукс", "мдаемон", "cthdth", "zoom", "подключаться к компьютеру сотрудника из дома", "чертить детали в 3д"];

const state = { q: "", root: "", onlyAvailable: false, sort: "relevance", searchId: null, sugTimer: null, sugSeq: 0, sel: -1, sugItems: [] };
const input = $("#q"), form = $("#form"), sug = $("#suggest"), box = $("#searchbox");

const ICON_SEARCH = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none"><circle cx="11" cy="11" r="7" stroke="currentColor" stroke-width="2"/><path d="M20 20l-3.5-3.5" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
const ICON_CAT = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none"><rect x="4" y="4" width="7" height="7" rx="2" stroke="currentColor" stroke-width="2"/><rect x="13" y="4" width="7" height="7" rx="2" stroke="currentColor" stroke-width="2"/><rect x="4" y="13" width="7" height="7" rx="2" stroke="currentColor" stroke-width="2"/><rect x="13" y="13" width="7" height="7" rx="2" stroke="currentColor" stroke-width="2"/></svg>';
const ICON_HIST = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M12 7v5l3 2" stroke="currentColor" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="12" r="8" stroke="currentColor" stroke-width="2"/></svg>';

// ---------- примеры и статистика ----------
const ex = $("#examples");
EXAMPLES.forEach((q) => {
  const b = document.createElement("button");
  b.className = "chip white"; b.type = "button"; b.textContent = q;
  b.onclick = () => { input.value = q; runSearch(q); };
  ex.appendChild(b);
});

// ---------- подсказки во время ввода ----------
input.addEventListener("input", () => {
  box.classList.toggle("has-text", !!input.value);
  clearTimeout(state.sugTimer);
  const v = input.value;
  if (!v.trim()) { closeSuggest(); return; }
  state.sugTimer = setTimeout(() => loadSuggest(v), 120);
});
input.addEventListener("focus", () => { if (input.value.trim() && sug.innerHTML) sug.classList.add("open"); });
document.addEventListener("click", (e) => { if (!box.contains(e.target)) closeSuggest(); });
$("#clear").onclick = () => { input.value = ""; box.classList.remove("has-text"); closeSuggest(); input.focus(); };

input.addEventListener("keydown", (e) => {
  if (!sug.classList.contains("open")) return;
  const n = state.sugItems.length;
  if (e.key === "ArrowDown") { e.preventDefault(); state.sel = (state.sel + 1) % n; markSel(); }
  else if (e.key === "ArrowUp") { e.preventDefault(); state.sel = (state.sel - 1 + n) % n; markSel(); }
  else if (e.key === "Escape") { closeSuggest(); }
  else if (e.key === "Enter" && state.sel >= 0) { e.preventDefault(); state.sugItems[state.sel].click(); }
});

function markSel() {
  state.sugItems.forEach((el, i) => el.classList.toggle("sel", i === state.sel));
  if (state.sel >= 0) state.sugItems[state.sel].scrollIntoView({ block: "nearest" });
}
function closeSuggest() { sug.classList.remove("open"); state.sel = -1; }

async function loadSuggest(v) {
  const seq = ++state.sugSeq;
  const r = await fetch("/api/suggest?q=" + encodeURIComponent(v)).then((r) => r.json()).catch(() => null);
  if (!r || seq !== state.sugSeq || input.value !== v) return;
  const left = [];
  (r.popular || []).forEach((q) => left.push(`<div class="sg-item" data-q="${esc(q)}">${ICON_HIST}<span>${esc(q)}</span></div>`));
  (r.completions || []).forEach((q) => left.push(`<div class="sg-item" data-q="${esc(q)}">${ICON_SEARCH}<span>${highlight(q, v)}</span></div>`));
  const cats = (r.categories || []).map((c) => `<div class="sg-item" data-q="${esc(c.name)}">${ICON_CAT}<span>${esc(c.name)}</span><span class="cat-n">${c.count}</span></div>`);
  const prods = (r.products || []).map((p) => `
    <a class="sg-prod" href="${esc(p.url)}" target="_blank" rel="noopener" data-pid="${p.id}">
      <img src="${esc(p.picture)}" alt="" loading="lazy" onerror="this.style.visibility='hidden'">
      <div><div class="t">${esc(p.title)}</div><div class="v">${esc(p.vendor)} · ${esc(p.category)}</div></div>
      <div class="p">${priceShort(p)}${p.badges.find((b) => b.kind === "promo") ? `<small style="color:var(--red)">${esc(p.badges.find((b) => b.kind === "promo").text)}</small>` : ""}</div>
    </a>`);
  if (!left.length && !prods.length) { closeSuggest(); return; }
  sug.innerHTML = `
    <div class="sg-col">${left.length ? "<h6>Запросы</h6>" + left.join("") : ""}${cats.length ? "<h6>Категории</h6>" + cats.join("") : ""}</div>
    <div class="sg-col">${prods.length ? "<h6>Товары</h6>" + prods.join("") : ""}</div>
    <div class="sg-foot"><span>↑↓ — выбор, Enter — открыть, Esc — закрыть</span><span>${r.ms} мс</span></div>`;
  state.sugItems = [...sug.querySelectorAll(".sg-item, .sg-prod")];
  state.sel = -1;
  sug.querySelectorAll(".sg-item").forEach((el) => el.onclick = () => { input.value = el.dataset.q; runSearch(el.dataset.q); });
  sug.querySelectorAll(".sg-prod").forEach((el, i) => el.addEventListener("click", () => logClick(+el.dataset.pid, i, "suggest")));
  sug.classList.add("open");
}

function highlight(text, q) {
  const words = q.toLowerCase().split(/\s+/).filter((w) => w.length > 1);
  let out = esc(text);
  words.forEach((w) => {
    const re = new RegExp("(" + w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")", "ig");
    out = out.replace(re, "<b>$1</b>");
  });
  return out;
}

function priceShort(p) {
  if (!p.price) return '<span style="color:var(--muted);font-weight:500">по запросу</span>';
  return (p.variants > 1 ? "от " : "") + rub(p.price);
}

// ---------- поиск ----------
form.addEventListener("submit", (e) => { e.preventDefault(); runSearch(input.value); });

async function runSearch(q, opts = {}) {
  q = (q || "").trim();
  if (!q) return;
  closeSuggest();
  if (q !== state.q) { state.root = ""; }
  Object.assign(state, opts, { q });
  document.body.classList.add("compact");
  $("#landing").style.display = "none";
  const url = new URL(location.href);
  url.searchParams.set("q", q);
  history.replaceState(null, "", url);
  $("#results").innerHTML = `<div class="layout"><div class="grid">${'<div class="skeleton"></div>'.repeat(4)}</div><div></div></div>`;
  const params = new URLSearchParams({ q, sort: state.sort, only_available: state.onlyAvailable });
  if (state.root) params.set("root", state.root);
  const r = await fetch("/api/search?" + params).then((r) => r.json());
  if (r.search_id) state.searchId = r.search_id;
  render(r);
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function render(r) {
  const u = r.understood;
  const tags = [];
  u.corrections.forEach((c) => tags.push(`<span class="tag fix"><span class="k">${esc(c.kind)}</span><s>${esc(c.from)}</s> → <b>${esc(c.to)}</b></span>`));
  u.synonyms.forEach((s) => tags.push(`<span class="tag syn"><span class="k">понимаем как</span>${esc(s.from)} → <b>${esc(s.to)}</b></span>`));
  if (u.ptype) tags.push(`<span class="tag type"><span class="k">ищем</span><b>${esc(u.ptype)}</b></span>`);
  if (u.semantic) tags.push(`<span class="tag ai"><span class="k">нейросеть</span><b>понимаем по смыслу</b></span>`);
  u.intents.slice(0, 2).forEach((i) => tags.push(`<span class="tag intent"><span class="k">${i.semantic ? "по смыслу — раздел" : "раздел"}</span><b>${esc(i.path.slice(-2).join(" › "))}</b></span>`));
  if (u.import) tags.push(`<span class="tag intent"><b>Импортозамещение</b></span>`);
  const understood = `<div class="understood"><span class="h">Запрос «${esc(r.query)}»</span>${tags.length ? tags.join("") : '<span class="tag">точное совпадение по каталогу</span>'}<span class="count" style="margin-left:auto">${r.ms} мс</span></div>`;

  const facets = r.facets.length > 1 ? r.facets : [];
  const facetHtml = facets.length ? `<button class="chip ${state.root ? "" : "on"}" data-root="">Все</button>` +
    facets.map((f) => `<button class="chip ${state.root === f.id ? "on" : ""}" data-root="${f.id}">${esc(f.name)} <span class="n">${f.count}</span></button>`).join("") : "";

  let notice = "";
  if (r.missing) {
    notice = `<div class="notice"><div class="ico">!</div><div><b>«${esc(r.missing.product)}» — ${esc(r.missing.reason)}</b>
      Посмотрите аналоги, которые есть в продаже:<div class="row">${r.missing.items.map((p) => `<button class="chip" data-open="${esc(p.url)}" data-pid="${p.id}">${esc(p.title)} · ${priceShort(p)}</button>`).join("")}</div></div></div>`;
  } else if (r.fallback || r.weak) {
    notice = `<div class="notice"><div class="ico">?</div><div><b>Точных совпадений мало</b>Показываем самые близкие по смыслу товары. Запрос сохранён в аналитике — он поможет пополнить каталог.</div></div>`;
  }

  const cards = r.items.map((p, i) => cardHtml(p, i)).join("");
  const side = sideHtml(r);
  $("#results").innerHTML = `
    ${understood}
    <div class="layout">
      <div>
        ${notice}
        <div class="toolbar">
          ${facetHtml}
          <span class="grow"></span>
          <label class="switch"><input type="checkbox" id="onlyAvail" ${state.onlyAvailable ? "checked" : ""}> Только в наличии</label>
          <select id="sort">
            <option value="relevance">По релевантности</option>
            <option value="price_asc">Сначала дешевле</option>
            <option value="price_desc">Сначала дороже</option>
          </select>
        </div>
        <div class="count" style="margin:-4px 0 12px">Найдено товаров: ${r.total}</div>
        <div class="grid">${cards}</div>
        ${r.cross_sell.length ? `<div class="section-title">Часто покупают вместе</div><div class="hscroll">${r.cross_sell.map((p, i) => cardHtml(p, i, "cross_sell")).join("")}</div>` : ""}
      </div>
      <aside class="side">${side}</aside>
    </div>`;
  $("#sort").value = state.sort;
  $("#sort").onchange = (e) => runSearch(state.q, { sort: e.target.value });
  $("#onlyAvail").onchange = (e) => runSearch(state.q, { onlyAvailable: e.target.checked });
  document.querySelectorAll("[data-root]").forEach((b) => b.onclick = () => runSearch(state.q, { root: b.dataset.root }));
  document.querySelectorAll("[data-open]").forEach((b) => b.onclick = () => { logClick(+b.dataset.pid, 0, "missing"); window.open(b.dataset.open, "_blank", "noopener"); });
  document.querySelectorAll("a[data-pid]").forEach((a) => a.addEventListener("click", () => logClick(+a.dataset.pid, +a.dataset.pos || 0, a.dataset.block || "results")));
}

function cardHtml(p, i, block = "results") {
  const badges = p.badges.filter((b) => b.kind !== "price").map((b) => `<span class="badge ${b.kind}">${esc(b.text)}</span>`).join("");
  const samePromo = p.old_price && Math.abs(p.promo_price - p.price) < 1;
  const promo = samePromo ? `<span class="old">${rub(p.old_price)}</span>` : "";
  const promoLine = p.old_price && !samePromo ? `<div class="promo-line">Акция: ${rub(p.promo_price)} <s>${rub(p.old_price)}</s></div>` : "";
  const price = p.price ? `<div class="price">${promo}${p.variants > 1 ? "<small>от </small>" : ""}${rub(p.price)}</div>` : `<div class="price req">Цена по запросу</div>`;
  const comp = p.competitor ? `<div class="comp">💰 ${esc(p.competitor.text)}: ${rub(p.competitor.their_price)} → у нас ${rub(p.price)}${p.competitor.demo ? ' <span class="demo">· демо-данные</span>' : ""}</div>` : "";
  const sub = p.subtitle ? `<div class="sub">${esc(p.subtitle)}</div>` : (p.more ? `<div class="sub">${p.more + 1} конфигурации</div>` : (p.variants > 1 ? `<div class="sub">${p.variants} вариантов поставки</div>` : ""));
  return `
    <a class="card" href="${esc(p.url)}" target="_blank" rel="noopener" data-pid="${p.id}" data-pos="${i}" data-block="${block}">
      <div class="img"><img src="${esc(p.picture)}" alt="" loading="lazy" onerror="this.style.visibility='hidden'"></div>
      <div class="badges">${badges}</div>
      ${p.reason ? `<div class="reason">${esc(p.reason)}</div>` : ""}
      <div class="vendor">${esc(p.vendor)}</div>
      <div class="title">${esc(p.title)}</div>
      ${sub}
      <div class="cat">${esc(p.category)}</div>
      ${comp}${promoLine}
      <div class="bottom">
        <div>${price}<div class="stock ${p.available ? "ok" : "no"}">${p.available ? "В наличии" : "Под заказ"}</div></div>
        <span class="btn sm">${p.available && p.price ? "Купить" : "Узнать"}</span>
      </div>
    </a>`;
}

function miniHtml(p, i, block) {
  const price = p.old_price ? `${rub(p.promo_price)}<s>${rub(p.old_price)}</s>` : (p.price ? `${p.variants > 1 ? "от " : ""}${rub(p.price)}` : "по запросу");
  return `<a class="mini" href="${esc(p.url)}" target="_blank" rel="noopener" data-pid="${p.id}" data-pos="${i}" data-block="${block}">
    <img src="${esc(p.picture)}" alt="" loading="lazy" onerror="this.style.visibility='hidden'">
    <div>${p.reason ? `<div class="reason" style="margin:0">${esc(p.reason)}</div>` : ""}<div class="t">${esc(p.title)}</div><div class="p">${price}</div></div></a>`;
}

function sideHtml(r) {
  const out = [];
  if (r.knowledge) {
    const k = r.knowledge;
    out.push(`<div class="panel kb"><h3>О вендоре: ${esc(k.name)}</h3>
      <div class="tags">${k.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>
      <p>${esc(k.about)}</p><a class="src" href="${esc(k.source)}" target="_blank" rel="noopener">Источник: официальный сайт ↗</a></div>`);
  }
  const promos = r.items.filter((p) => p.old_price || p.competitor).slice(0, 3);
  if (promos.length) {
    out.push(`<div class="panel"><h3>Выгодно сейчас</h3><p class="hint">Акции и цена ниже, чем у конкурентов</p>${promos.map((p, i) => miniHtml({ ...p, reason: p.old_price ? `Скидка ${Math.round(100 * (p.old_price - p.promo_price) / p.old_price)}%` : p.competitor.text }, i, "promo")).join("")}</div>`);
  }
  if (r.alternatives.length) {
    out.push(`<div class="panel"><h3>Аналоги</h3><p class="hint">Та же задача — другой производитель</p>${r.alternatives.map((p, i) => miniHtml(p, i, "alternatives")).join("")}</div>`);
  }
  return out.join("");
}

function logClick(pid, pos, block) {
  const body = JSON.stringify({ search_id: state.searchId, product_id: pid, position: pos, block });
  if (navigator.sendBeacon) navigator.sendBeacon("/api/click", new Blob([body], { type: "application/json" }));
  else fetch("/api/click", { method: "POST", headers: { "Content-Type": "application/json" }, body });
}

// ---------- запрос из адресной строки ----------
const initial = new URL(location.href).searchParams.get("q");
if (initial) { input.value = initial; box.classList.add("has-text"); runSearch(initial); }

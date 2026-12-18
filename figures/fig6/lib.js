// Drawing kit of Fig 6 (units, colours, text, axes, layout check).

export const PT = 0.3528;
export const LW = { axis: 0.5 * PT, thin: 0.75 * PT, data: 1.0 * PT, ring: 0.3 * PT };
export const FONT = '"Liberation Sans", Arial, sans-serif';
export const INK = "#1a1a1a";

const PURPLE = "#7A6EF7";
export const METHOD = {
  "BattPFN":                               { col: "#1F5EAD", mk: "circle",  fill: true,  dash: "",        band: "#A8C7EB", z: 9 },
  "BattPFN (TabPFN-style prior)":          { col: "#7FA7D9", mk: "circle",  fill: false, dash: "1.1 0.7", z: 5 },
  "Synthetic-data model":                  { col: PURPLE,    mk: "diamond", fill: false, dash: "",        z: 4 },
  "Synthetic-data model, fine-tuned":      { col: PURPLE,    mk: "diamond", fill: true,  dash: "",        z: 6 },
  "Real-data model":                       { col: "#EB6933", mk: "square",  fill: false, dash: "",        z: 3 },
  "Real-data model, fine-tuned":           { col: "#EB6933", mk: "square",  fill: true,  dash: "",        z: 7 },
  "Real-data model (same chemistry seen)": { col: "#F4AD89", mk: "square",  fill: true,  dash: "1.1 0.7", z: 2 },
};

export const f = v => (+v).toFixed(3).replace(/\.?0+$/, "");
export function rich(s, size) {
  let o = ""; const re = /(\$[^$]+\$|~[^~]+~|\^[^^]+\^|\*[^*]+\*|@[^@]+@)/g; let pend = 0;
  const seg = (txt, attrs = "") => { const dy = pend ? ` dy="${f(pend)}"` : ""; pend = 0; return `<tspan${dy}${attrs}>${txt}</tspan>`; };
  for (const p of String(s).split(re)) { if (!p) continue; const inner = p.slice(1, -1);
    if (p[0] === "$" && p.length > 1 && p.endsWith("$")) o += seg(inner, ' font-style="italic"');
    else if (p[0] === "~" && p.endsWith("~") && p.length > 1) { const sz = Math.max(6, size * 0.78), d = size * 0.24 * PT; pend += d; o += seg(rich(inner, sz), ` font-size="${f(sz * PT)}"`); pend -= d; }
    else if (p[0] === "^" && p.endsWith("^") && p.length > 1) { const sz = Math.max(6, size * 0.78), d = -size * 0.33 * PT; pend += d; o += seg(rich(inner, sz), ` font-size="${f(sz * PT)}"`); pend -= d; }
    else if (p[0] === "*" && p.endsWith("*") && p.length > 1) o += seg(inner, ' font-weight="bold"');
    else if (p[0] === "@" && p.endsWith("@") && p.length > 1) o += seg(inner, ' font-weight="bold" font-style="italic"');
    else o += seg(p); }
  return o;
}
export function T(x, y, s, { size = 7, anchor = "start", rot = 0, fill = "#000", cls = "" } = {}) {
  const tr = rot ? ` transform="rotate(${rot} ${f(x)} ${f(y)})"` : "";
  return `<text${cls ? ` class="${cls}"` : ""} x="${f(x)}" y="${f(y)}" font-size="${f(size * PT)}" text-anchor="${anchor}" fill="${fill}"${tr}>${rich(s, size)}</text>`;
}
export const lin = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
export const logs = (d0, d1, r0, r1) => v => r0 + (Math.log10(v) - Math.log10(d0)) / (Math.log10(d1) - Math.log10(d0)) * (r1 - r0);
export const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

export function logDomain(vals, padFrac = 0.06) {
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const l0 = Math.log10(lo), l1 = Math.log10(hi), p = (l1 - l0) * padFrac + 0.02;
  return [10 ** (l0 - p), 10 ** (l1 + p)];
}
export function logTicks(d0, d1, mant = [1, 2, 5]) {
  const out = [];
  for (let e = Math.floor(Math.log10(d0)) - 1; e <= Math.ceil(Math.log10(d1)) + 1; e++)
    for (const m of mant) { const v = +(m * 10 ** e).toPrecision(6); if (v >= d0 * 0.999 && v <= d1 * 1.001) out.push(v); }
  return out;
}
export function logMinor(d0, d1) {
  const out = [];
  for (let e = Math.floor(Math.log10(d0)) - 1; e <= Math.ceil(Math.log10(d1)) + 1; e++)
    for (let m = 1; m <= 9; m++) { const v = +(m * 10 ** e).toPrecision(6); if (v >= d0 && v <= d1) out.push(v); }
  return out;
}
export function linTicks(d0, d1, step) {
  const out = []; for (let v = Math.ceil(d0 / step - 1e-9) * step; v <= d1 + 1e-9; v += step) out.push(+v.toFixed(6)); return out;
}

export function marker(type, x, y, c, filled, sz = 1.3) {
  const r = sz / 2, st = filled ? `fill="${c}" stroke="#fff" stroke-width="${f(LW.ring)}"` : `fill="#fff" stroke="${c}" stroke-width="${f(LW.thin)}"`;
  if (type === "circle") return `<circle class="mk" cx="${f(x)}" cy="${f(y)}" r="${f(r)}" ${st}/>`;
  if (type === "square") { const s = r * 0.88; return `<rect class="mk" x="${f(x - s)}" y="${f(y - s)}" width="${f(2 * s)}" height="${f(2 * s)}" ${st}/>`; }
  const d = r * 1.22; return `<path class="mk" d="M${f(x)},${f(y - d)}L${f(x + d)},${f(y)}L${f(x)},${f(y + d)}L${f(x - d)},${f(y)}Z" ${st}/>`;
}
export const polyline = (pts, c, { w = LW.data, dash = "", cls = "dl" } = {}) =>
  `<path class="${cls}" d="${pts.map((p, i) => `${i ? "L" : "M"}${f(p[0])},${f(p[1])}`).join("")}" fill="none" stroke="${c}" stroke-width="${f(w)}" stroke-linejoin="round" stroke-linecap="round"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
export const band = (pts, c, op = 0.55) =>
  `<path class="bd" d="M${pts.map(p => `${f(p[0])},${f(p[2])}`).join("L")}L${pts.slice().reverse().map(p => `${f(p[0])},${f(p[1])}`).join("L")}Z" fill="${c}" fill-opacity="${op}"/>`;
export const whisker = (x, y0, y1, c) => `<path class="wh" d="M${f(x)},${f(y0)}V${f(y1)}" stroke="${c}" stroke-width="${f(LW.thin)}" stroke-linecap="butt"/>`;
export const hit = (x, y, txt, r = 1.1) => `<circle class="hit" cx="${f(x)}" cy="${f(y)}" r="${f(r)}" fill="transparent" data-t="${esc(txt)}"/>`;

export function swatch(name, x, y, { withBand = false, len = 5.2 } = {}) {
  const m = METHOD[name]; let s = "";
  if (withBand && m.band) s += `<rect x="${f(x)}" y="${f(y - 0.95)}" width="${f(len)}" height="1.9" rx="0.35" fill="${m.band}" fill-opacity="0.55"/>`;
  s += `<path d="M${f(x)},${f(y)}H${f(x + len)}" stroke="${m.col}" stroke-width="${f(LW.data)}"${m.dash ? ` stroke-dasharray="${m.dash}"` : ""}/>`;
  s += marker(m.mk, x + len / 2, y, m.col, m.fill);
  return s;
}

export const TL = 0.8;
export function frameAxes(px0, px1, py0, py1) { return `<path d="M${f(px0)},${f(py0)}V${f(py1)}H${f(px1)}" fill="none" stroke="#000" stroke-width="${f(LW.axis)}"/>`; }
export function yTicks(px0, Y, ticks, lab, minor = [], { labels = true } = {}) {
  let s = "";
  for (const v of ticks) s += `<path d="M${f(px0)},${f(Y(v))}h${-TL}" stroke="#000" stroke-width="${f(LW.axis)}"/>` + (labels ? T(px0 - TL - 0.6, Y(v) + 0.85, lab(v), { anchor: "end" }) : "");
  for (const v of minor) if (!ticks.includes(v)) s += `<path d="M${f(px0)},${f(Y(v))}h${-TL * 0.55}" stroke="#000" stroke-width="${f(LW.axis * 0.8)}"/>`;
  return s;
}
export function grid(px0, px1, Y, ticks) { return ticks.map(v => `<path d="M${f(px0 + LW.axis)},${f(Y(v))}H${f(px1)}" stroke="#e4e7eb" stroke-width="${f(0.35 * PT)}"/>`).join(""); }
export function xTicksK(X, py1, ks) {
  let s = ""; ks.forEach(k => { s += `<path d="M${f(X(k))},${f(py1)}v${TL}" stroke="#000" stroke-width="${f(LW.axis)}"/>` + T(X(k), py1 + TL + 2.6, String(k), { anchor: "middle" }); }); return s;
}
export const xLabelK = (px0, px1, py1) => T((px0 + px1) / 2, py1 + 7.2, "Reference cells, $k$", { anchor: "middle" });
export const yLabel = (x, py0, py1, s) => T(x, (py0 + py1) / 2, s, { anchor: "middle", rot: -90 });
export function textWidth(s, size = 7) {
  const tmp = document.createElementNS("http://www.w3.org/2000/svg", "svg"); tmp.setAttribute("style", "position:absolute;visibility:hidden"); document.body.appendChild(tmp);
  tmp.innerHTML = `<text font-family='${FONT}' font-size="${f(size * PT)}">${rich(s, size)}</text>`;
  const w = tmp.firstChild.getComputedTextLength(); tmp.remove(); return w;
}
export function legendRow(items, cx, y, { sw = 5.2, tg = 1.2, gap = 5.5 } = {}) {
  const it = items.map(m => typeof m === "string" ? { label: m, draw: (x) => swatch(m, x, y, { withBand: m === "BattPFN", len: sw }) } : m);
  const wid = it.map(o => textWidth(o.label));
  const tot = wid.reduce((s, w) => s + sw + tg + w, 0) + gap * (wid.length - 1);
  let x = cx - tot / 2, out = "";
  it.forEach((o, i) => { out += `<g class="own">${o.draw(x)}${T(x + sw + tg, y + 0.85, o.label)}</g>`; x += sw + tg + wid[i] + gap; });
  return out;
}

export function scaffold(W, H) {
  const F = { W, H, defs: "", under: "", img: "", out: "", hits: "", obst: [] };
  const mk = {};
  F.arrow = (d, { c = "#33383d", w = 0.75 * PT, dash = "", cls = "arr" } = {}) => {
    if (!mk[c]) { mk[c] = "am" + Object.keys(mk).length; F.defs += `<marker id="${mk[c]}" viewBox="0 0 7 6" refX="6" refY="3" markerWidth="2.1" markerHeight="1.8" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L7,3 L0,6 L1.6,3 Z" fill="${c}"/></marker>`; }
    return `<path class="${cls}" d="${d}" fill="none" stroke="${c}" stroke-width="${f(w)}" stroke-linecap="round"${dash ? ` stroke-dasharray="${dash}"` : ""} marker-end="url(#${mk[c]})"/>`;
  };
  F.lead = d => `<path class="lead" d="${d}" fill="none" stroke="#000" stroke-width="${f(LW.axis)}"/>`;
  F.panel = (fx, fy, fw, fh) => ({ x0: fx, y0: fy, x1: fx + fw, y1: fy + fh });
  F.title = (x, y, letter, s) => T(x, y, `*${letter}*`, { size: 9 }) + T(x + 3.0, y, `*${s}*`, { size: 8 });
  F.finish = () => {
    const svg = `<svg id="fig" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${W}mm" height="${H}mm" viewBox="0 0 ${W} ${H}" font-family='${FONT}'>
<defs>${F.defs}</defs><rect width="${W}" height="${H}" fill="#fff"/>${F.under}${F.img}${F.out}<g class="hov">${F.hits}</g></svg>`;
    document.getElementById("fig").innerHTML = svg;
    const tip = document.getElementById("tip"), wrap = document.getElementById("wrap");
    wrap.addEventListener("mousemove", e => { const t = e.target.closest(".hit"); if (!t) { tip.style.display = "none"; return; }
      const r = wrap.getBoundingClientRect(); tip.innerHTML = t.dataset.t; tip.style.display = "block";
      tip.style.left = (e.clientX - r.left + 12) + "px"; tip.style.top = (e.clientY - r.top + 12) + "px"; });
    wrap.addEventListener("mouseleave", () => { tip.style.display = "none"; });
    document.getElementById("check").textContent = JSON.stringify(overlapCheck(W, F.H, F.obst));
    document.body.setAttribute("data-done", "1");
  };
  return F;
}

export function overlapCheck(W, H, OBST = []) {
  const sv = document.querySelector("#fig svg");
  const inv = sv.getScreenCTM().inverse();
  const texts = [...sv.querySelectorAll("text")].filter(t => t.textContent.trim()).map(t => {
    const b = t.getBBox(), fs = +t.getAttribute("font-size");
    const y0 = b.y + 0.16 * fs, y1 = b.y + b.height - (/[gjpqy(),|]/.test(t.textContent) ? 0 : 0.17 * fs);
    const m = inv.multiply(t.getScreenCTM());
    const pts = [[b.x, y0], [b.x + b.width, y0], [b.x, y1], [b.x + b.width, y1]].map(([x, y]) => { const p = new DOMPoint(x, y).matrixTransform(m); return [p.x, p.y]; });
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    return { s: t.textContent, b: { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys) }, el: t, loc: { x0: b.x, x1: b.x + b.width, y0, y1 }, toLoc: m.inverse() };
  });
  const grow = (b, m) => ({ x0: b.x0 - m, y0: b.y0 - m, x1: b.x1 + m, y1: b.y1 + m });
  const ov = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  const own = (a, b) => a.closest("g.own") && a.closest("g.own") === b.closest("g.own");
  const issues = [];
  const block = (a, b) => { const xa = +a.el.getAttribute("x"), xb = +b.el.getAttribute("x"), ya = +a.el.getAttribute("y"), yb = +b.el.getAttribute("y");
    return Math.abs(xa - xb) < 0.6 && Math.abs(ya - yb) < 3.5 && a.el.getAttribute("text-anchor") === b.el.getAttribute("text-anchor"); };
  const pair = (a, b) => a.el.closest("g.pair") && a.el.closest("g.pair") === b.el.closest("g.pair");
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
    const m = block(texts[i], texts[j]) || pair(texts[i], texts[j]) ? 0.05 : 0.5;
    if (ov(grow(texts[i].b, m), grow(texts[j].b, m))) issues.push(`TEXT/TEXT "${texts[i].s}" x "${texts[j].s}" @${texts[i].b.x0.toFixed(1)},${texts[i].b.y0.toFixed(1)}`);
  }
  const paths = [...sv.querySelectorAll("path.arr, path.lead, path.dl, path.wh, path.ref")];
  paths.forEach(p => { const L = p.getTotalLength(); const pts = []; for (let s = 0; s <= L; s += 0.2) pts.push(p.getPointAtLength(s)); pts.push(p.getPointAtLength(L));
    const m = p.classList.contains("lead") ? 0.5 : 1.0;
    texts.forEach(o => { if (own(o.el, p)) return;
      const L = o.loc; if (pts.some(q => { const u = new DOMPoint(q.x, q.y).matrixTransform(o.toLoc); return u.x > L.x0 - m && u.x < L.x1 + m && u.y > L.y0 - m && u.y < L.y1 + m; }))
        issues.push(`TEXT/${p.getAttribute("class")} "${o.s}" @${o.b.x0.toFixed(1)},${o.b.y0.toFixed(1)}`); }); });
  [...sv.querySelectorAll(".mk")].forEach(e => { const bb = e.getBBox(); const b = { x0: bb.x, y0: bb.y, x1: bb.x + bb.width, y1: bb.y + bb.height };
    texts.forEach(o => { if (own(o.el, e)) return; if (ov(grow(o.b, 1.0), b)) issues.push(`TEXT/MARK "${o.s}" @${o.b.x0.toFixed(1)},${o.b.y0.toFixed(1)}`); }); });
  [...sv.querySelectorAll("path.bd")].forEach(p => texts.forEach(o => { if (own(o.el, p)) return; const g = grow(o.b, 1.0);
    for (let x = g.x0; x <= g.x1; x += 0.25) for (let y = g.y0; y <= g.y1; y += 0.25)
      if (p.isPointInFill(new DOMPoint(x, y))) { issues.push(`TEXT/BAND "${o.s}" @${o.b.x0.toFixed(1)},${o.b.y0.toFixed(1)}`); return; } }));
  OBST.forEach(ob => texts.forEach(o => { if (ov(grow(o.b, 1.0), ob)) issues.push(`TEXT/OBJ "${o.s}" x ${ob.id}`); }));
  texts.forEach(o => { const r = o.b; if (r.x0 < 0.8 || r.y0 < 0.8 || r.x1 > W - 0.8 || r.y1 > H - 0.8) issues.push(`FRAME "${o.s}" ${[r.x0, r.y0, r.x1, r.y1].map(v => v.toFixed(1))}`); });
  const ext = texts.reduce((a, o) => [Math.min(a[0], o.b.x0), Math.min(a[1], o.b.y0), Math.max(a[2], o.b.x1), Math.max(a[3], o.b.y1)], [1e9, 1e9, -1e9, -1e9]);
  return { n: texts.length, obj: OBST.length, ext: ext.map(v => +v.toFixed(2)), issues };
}

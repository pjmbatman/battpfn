// Drawing kit of Fig 4 (units, colours, text, axes, layout check).

export const PT = 0.3528;
export const LW = { axis: 0.5 * PT, thin: 0.75 * PT, data: 1.0 * PT, thick: 1.25 * PT, grid: 0.3 * PT };
export const FONT = '"Liberation Sans", Arial, sans-serif';
export const INK = "#000";
export const C = {
  pfn: "#1F5EAD", band: "#A8C7EB", band0: "#d9e6f5", hier: "#0E3F7E", tab: "#7FA7D9", syn: "#6150D6", real: "#EB6933", realSeen: "#F2A57E",
  grid: "#dfe3e8", sep: "#b4bcc5",
  fam: { NMC: "#2F6DB5", NCA: "#2BA37A", LFP: "#C8962E", LCO: "#B5539A", Na: "#E0662F" },
};
export const DASH = { h: "0.7 0.6", eol: "1.2 0.8", truth: "0.25 0.75", k0: "0.9 0.5", alt: "1.4 0.7" };
export const METH = {
  "BattPFN": { c: C.pfn, shape: "circle", hollow: false, dash: "" },
  "BattPFN (hierarchical prior)": { c: C.hier, shape: "triangle", hollow: false, dash: "" },
  "BattPFN (TabPFN-style prior)": { c: C.tab, shape: "circle", hollow: true, dash: DASH.alt },
  "Synthetic-data model": { c: C.syn, shape: "diamond", hollow: true, dash: "" },
  "Synthetic-data model, fine-tuned": { c: C.syn, shape: "diamond", hollow: false, dash: "" },
  "Real-data model": { c: C.real, shape: "square", hollow: true, dash: "" },
  "Real-data model, fine-tuned": { c: C.real, shape: "square", hollow: false, dash: "" },
  "Real-data model (same chemistry seen)": { c: C.realSeen, shape: "square", hollow: false, dash: DASH.alt },
};
export const CHEM = {
  NMC: { name: "NMC", fam: ["NMC"] }, NCA: { name: "NCA", fam: ["NCA"] }, LFP: { name: "LFP", fam: ["LFP"] },
  LCO: { name: "LCO", fam: ["LCO"] }, "LCO-NMC": { name: "LCO–NMC", fam: ["LCO", "NMC"] },
  "NMC-NCA": { name: "NMC–NCA", fam: ["NMC", "NCA"] }, Na: { name: "Na-ion", fam: ["Na"] },
  All: { name: "All (chemistry-balanced)", fam: [] },
};

export const f = v => (+v).toFixed(3).replace(/\.?0+$/, "");
export const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
export function rich(s, size) {
  let o = ""; const re = /(\$[^$]+\$|~[^~]+~|\^[^^]+\^|\*[^*]+\*)/g; let pend = 0;
  const seg = (txt, attrs = "") => { const dy = pend ? ` dy="${f(pend)}"` : ""; pend = 0; return `<tspan${dy}${attrs}>${txt.replace(/§/g, "*")}</tspan>`; };
  for (const p of s.split(re)) {
    if (!p) continue; const inner = p.slice(1, -1);
    if (p[0] === "$") o += seg(inner, ' font-style="italic"');
    else if (p[0] === "~") { const sz = Math.max(6, size * 0.78), d = size * 0.24 * PT; pend += d; o += seg(rich(inner, sz), ` font-size="${f(sz * PT)}"`); pend -= d; }
    else if (p[0] === "^") { const sz = Math.max(6, size * 0.78), d = -size * 0.33 * PT; pend += d; o += seg(rich(inner, sz), ` font-size="${f(sz * PT)}"`); pend -= d; }
    else if (p[0] === "*") o += seg(rich(inner, size), ' font-weight="bold"');
    else o += seg(p);
  }
  return o;
}
export function T(x, y, s, { size = 7, anchor = "start", rot = 0, fill = INK, cls = "" } = {}) {
  const tr = rot ? ` transform="rotate(${rot} ${f(x)} ${f(y)})"` : "";
  return `<text${cls ? ` class="${cls}"` : ""} x="${f(x)}" y="${f(y)}" font-size="${f(size * PT)}" text-anchor="${anchor}" fill="${fill}"${tr}>${rich(s, size)}</text>`;
}
let _ms;
export function measure(s, size = 7) {
  if (!_ms) { _ms = document.createElementNS("http://www.w3.org/2000/svg", "svg"); _ms.setAttribute("style", "position:absolute;left:-9999px;top:0;width:500mm;height:20mm"); _ms.setAttribute("viewBox", "0 0 500 20"); _ms.setAttribute("font-family", FONT); document.body.appendChild(_ms); }
  _ms.innerHTML = T(0, 10, s, { size }); return _ms.firstChild.getBBox().width;
}
export const lin = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
export const lg = (d0, d1, r0, r1) => { const a = Math.log10(d0), b = Math.log10(d1); return v => r0 + (Math.log10(v) - a) / (b - a) * (r1 - r0); };
export const P = pts => pts.filter(Boolean).map((p, i) => (i ? "L" : "M") + f(p[0]) + "," + f(p[1])).join("");
export function line(pts, col, w, { dash = "", cls = "crv", cap = "round", clip = "" } = {}) {
  return `<path class="${cls}" d="${P(pts)}" fill="none" stroke="${col}" stroke-width="${f(w)}" stroke-linecap="${dash && cap === "round" && dash !== DASH.truth ? "butt" : cap}" stroke-linejoin="round"${dash ? ` stroke-dasharray="${dash}"` : ""}${clip ? ` clip-path="url(#${clip})"` : ""}/>`;
}
export function marker(shape, x, y, r, col, hollow, cls = "mk") {
  const st = hollow ? `fill="#fff" stroke="${col}" stroke-width="${f(LW.thin)}"` : `fill="${col}" stroke="#fff" stroke-width="${f(0.3 * PT)}"`;
  if (shape === "square") { const a = r * 0.86; return `<rect class="${cls}" x="${f(x - a)}" y="${f(y - a)}" width="${f(2 * a)}" height="${f(2 * a)}" ${st}/>`; }
  if (shape === "triangle") { const a = r * 1.25; return `<path class="${cls}" d="M${f(x)},${f(y - a)}L${f(x + a * 0.95)},${f(y + a * 0.62)}L${f(x - a * 0.95)},${f(y + a * 0.62)}Z" ${st}/>`; }
  if (shape === "diamond") return `<path class="${cls}" d="M${f(x)},${f(y - r * 1.3)}L${f(x + r * 1.1)},${f(y)}L${f(x)},${f(y + r * 1.3)}L${f(x - r * 1.1)},${f(y)}Z" ${st}/>`;
  return `<circle class="${cls}" cx="${f(x)}" cy="${f(y)}" r="${f(r)}" ${st}/>`;
}
export const hit = (x, y, r, t) => `<circle class="hit" cx="${f(x)}" cy="${f(y)}" r="${f(r)}" fill="transparent" data-t="${esc(t)}"/>`;
export function logTicks(lo, hi) {
  const out = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) for (const m of [1, 2, 5]) {
    const v = m * 10 ** e; if (v >= lo * 0.999 && v <= hi * 1.001) out.push([v, String(+v.toPrecision(3))]);
  }
  return out;
}
export function logRange(vals, padLo = 1.3, padHi = 1.3) {
  const v = vals.filter(x => x != null && x > 0); return [Math.min(...v) / padLo, Math.max(...v) * padHi];
}
export function axes(X, Y, px0, px1, py0, py1, { xt = [], yt = [], xl = "", yl = "", ylx = 6.3, ylab = true, minor = [] } = {}) {
  let s = `<path class="ax" d="M${f(px0)},${f(py0)}V${f(py1)}H${f(px1)}" fill="none" stroke="#000" stroke-width="${f(LW.axis)}"/>`;
  for (const [v, t] of xt) s += `<path d="M${f(X(v))},${f(py1)}v0.8" stroke="#000" stroke-width="${f(LW.axis)}"/>` + (t ? T(X(v), py1 + 3.3, t, { anchor: "middle" }) : "");
  for (const v of minor) s += `<path d="M${f(X(v))},${f(py1)}v0.45" stroke="#000" stroke-width="${f(LW.grid)}"/>`;
  for (const [v, t] of yt) s += `<path d="M${f(px0)},${f(Y(v))}h-0.8" stroke="#000" stroke-width="${f(LW.axis)}"/>` + (t && ylab ? T(px0 - 1.3, Y(v) + 0.85, t, { anchor: "end" }) : "");
  if (xl) s += T((px0 + px1) / 2, py1 + 6.4, xl, { anchor: "middle" });
  if (yl) s += T(px0 - ylx, (py0 + py1) / 2, yl, { anchor: "middle", rot: -90 });
  return s;
}
export function swatch(kind, x, y, w, o = {}) {
  if (kind === "line") return line([[x, y], [x + w, y]], o.c || INK, o.w || LW.data, { dash: o.dash || "", cls: "sw" });
  if (kind === "band") return `<rect x="${f(x)}" y="${f(y - 0.95)}" width="${f(w)}" height="1.9" fill="${o.fill}"/>` + line([[x, y], [x + w, y]], o.c, o.w || LW.data, { dash: o.dash || "", cls: "sw" });
  if (kind === "vline") return line([[x + w / 2, y - 1.4], [x + w / 2, y + 1.4]], INK, LW.axis, { dash: o.dash, cls: "sw" });
  if (kind === "meth") { const m = METH[o.m]; return (o.line ? line([[x, y], [x + w, y]], m.c, LW.data, { dash: m.dash, cls: "sw" }) : "") + marker(m.shape, x + w / 2, y, o.r || 0.6, m.c, m.hollow, "sw"); }
  if (kind === "whisker") return line([[x, y], [x + w, y]], INK, LW.thin, { cls: "sw", cap: "butt" });
  return "";
}

export function flatLayer() {
  let svg = "";
  return {
    cell(cx, yb, fams, { s = 1.7 } = {}) {
      const y1 = yb - 0.55, y0 = y1 - s, x0 = cx - s / 2, id = "sw" + Math.round(cx * 100) + "_" + Math.round(yb * 100);
      if (fams.length > 1) {
        svg += `<clipPath id="${id}"><rect x="${f(x0)}" y="${f(y0)}" width="${f(s)}" height="${f(s)}" rx="0.25"/></clipPath>` +
          `<g clip-path="url(#${id})"><rect x="${f(x0)}" y="${f(y0)}" width="${f(s / 2)}" height="${f(s)}" fill="${C.fam[fams[0]]}"/>` +
          `<rect x="${f(x0 + s / 2)}" y="${f(y0)}" width="${f(s / 2)}" height="${f(s)}" fill="${C.fam[fams[1]]}"/></g>`;
      } else svg += `<rect x="${f(x0)}" y="${f(y0)}" width="${f(s)}" height="${f(s)}" rx="0.25" fill="${C.fam[fams[0]]}"/>`;
      return { top: y0, w: s };
    },
    render() { return svg; },
  };
}

export function layoutCheck(sv, W, H, cards = [], obst = []) {
  const inv = sv.getScreenCTM().inverse();
  const texts = [...sv.querySelectorAll("text")].filter(t => t.textContent.trim()).map(t => {
    const b = t.getBBox(), fs = +t.getAttribute("font-size");
    const y0 = b.y + 0.16 * fs, y1 = b.y + b.height - (/[gjpqy(),|]/.test(t.textContent) ? 0 : 0.17 * fs);
    const m = inv.multiply(t.getScreenCTM());
    const pts = [[b.x, y0], [b.x + b.width, y0], [b.x, y1], [b.x + b.width, y1]].map(([x, y]) => { const p = new DOMPoint(x, y).matrixTransform(m); return [p.x, p.y]; });
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    return { s: t.textContent, on: t.classList.contains("on"), b: { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys) }, el: t, loc: { x0: b.x, x1: b.x + b.width, y0, y1 }, toLoc: m.inverse() };
  });
  const grow = (b, m) => ({ x0: b.x0 - m, y0: b.y0 - m, x1: b.x1 + m, y1: b.y1 + m });
  const ov = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  const issues = [];
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) if (ov(grow(texts[i].b, 0.5), grow(texts[j].b, 0.5))) issues.push(`TEXT/TEXT "${texts[i].s}" x "${texts[j].s}" @${texts[i].b.x0.toFixed(1)},${texts[i].b.y0.toFixed(1)}`);
  const paths = [...sv.querySelectorAll("path.arr, path.lead, path.crv, path.ax")];
  paths.forEach(p => {
    const cls = p.getAttribute("class"), m = cls === "arr" ? 1.0 : 0.5, L = p.getTotalLength(), pts = [];
    for (let s = 0; s <= L; s += 0.25) pts.push(p.getPointAtLength(s));
    const cp = p.getAttribute("clip-path"); let clipR = null;
    if (cp) { const r = sv.querySelector(cp.slice(4, -1) + " rect"); if (r) clipR = { x0: +r.getAttribute("x"), y0: +r.getAttribute("y"), x1: +r.getAttribute("x") + +r.getAttribute("width"), y1: +r.getAttribute("y") + +r.getAttribute("height") }; }
    const vis = clipR ? pts.filter(q => q.x >= clipR.x0 && q.x <= clipR.x1 && q.y >= clipR.y0 && q.y <= clipR.y1) : pts;
    texts.forEach(o => {
      const bb = grow(o.b, m + 0.5); if (!vis.some(q => q.x > bb.x0 && q.x < bb.x1 && q.y > bb.y0 && q.y < bb.y1)) return;
      if (cls === "ax") return;
      if (vis.some(q => { const u = new DOMPoint(q.x, q.y).matrixTransform(o.toLoc); return u.x > o.loc.x0 - m && u.x < o.loc.x1 + m && u.y > o.loc.y0 - m && u.y < o.loc.y1 + m; })) issues.push(`TEXT/${cls} "${o.s}" @${o.b.x0.toFixed(1)},${o.b.y0.toFixed(1)}`);
    });
  });
  [...sv.querySelectorAll("path.ax")].forEach(p => { const L = p.getTotalLength(); const pts = []; for (let s = 0; s <= L; s += 0.25) pts.push(p.getPointAtLength(s));
    texts.forEach(o => { if (pts.some(q => q.x > o.b.x0 - 0.3 && q.x < o.b.x1 + 0.3 && q.y > o.b.y0 - 0.3 && q.y < o.b.y1 + 0.3)) issues.push(`TEXT/axis "${o.s}"`); }); });
  [...sv.querySelectorAll(".mk")].forEach(e => { const b = e.getBBox(), r = { x0: b.x, y0: b.y, x1: b.x + b.width, y1: b.y + b.height };
    texts.forEach(o => { if (ov(grow(o.b, 0.5), r)) issues.push(`TEXT/marker "${o.s}"`); }); });
  obst.forEach(o => texts.forEach(t => { if (!t.on && ov(grow(t.b, 0.4), o)) issues.push(`TEXT/ball "${t.s}" x ${o.id}`); }));
  for (let i = 0; i < obst.length; i++) for (let j = i + 1; j < obst.length; j++) if (ov(grow(obst[i], 0.3), grow(obst[j], 0.3))) issues.push(`BALL/BALL ${obst[i].id} x ${obst[j].id}`);
  [...sv.querySelectorAll("path.dag, rect.plate")].forEach(p => { const pts = [];
    if (p.tagName === "rect") { const x = +p.getAttribute("x"), y = +p.getAttribute("y"), w = +p.getAttribute("width"), h = +p.getAttribute("height");
      for (let s = 0; s <= w; s += 0.2) { pts.push({ x: x + s, y }); pts.push({ x: x + s, y: y + h }); } for (let s = 0; s <= h; s += 0.2) { pts.push({ x, y: y + s }); pts.push({ x: x + w, y: y + s }); } }
    else { const L = p.getTotalLength(); for (let s = 0; s <= L; s += 0.2) pts.push(p.getPointAtLength(s)); }
    texts.forEach(t => { const bb = grow(t.b, t.on ? 0.05 : 0.6); if (pts.some(q => q.x > bb.x0 && q.x < bb.x1 && q.y > bb.y0 && q.y < bb.y1)) issues.push(`TEXT/${p.getAttribute("class")} "${t.s}"`); });
    if (p.tagName !== "rect") { const L = p.getTotalLength(), inner = pts.filter((q, i) => i * 0.2 > 0.5 && i * 0.2 < L - 0.5);
      obst.forEach(o => { const bb = grow(o, -0.3); if (inner.some(q => q.x > bb.x0 && q.x < bb.x1 && q.y > bb.y0 && q.y < bb.y1)) issues.push(`EDGE/ball x ${o.id}`); }); }
    else obst.forEach(o => { const bb = grow(o, 0.25); if (pts.some(q => q.x > bb.x0 && q.x < bb.x1 && q.y > bb.y0 && q.y < bb.y1)) issues.push(`PLATE/ball x ${o.id}`); });
  });
  cards.forEach(c => texts.forEach(o => { const t = o.b; if (ov(t, c) && !(t.x0 >= c.x0 + 1 && t.x1 <= c.x1 - 1 && t.y0 >= c.y0 + 1 && t.y1 <= c.y1 - 1)) issues.push(`TEXT/card-edge "${o.s}"`); }));
  texts.forEach(o => { const r = o.b; if (r.x0 < 1.0 || r.y0 < 1.0 || r.x1 > W - 1.0 || r.y1 > H - 1.0) issues.push(`FRAME "${o.s}"`); });
  return { n: texts.length, issues };
}

export function tooltips(wrap) {
  const tip = document.getElementById("tip");
  wrap.addEventListener("mousemove", e => {
    const t = e.target.closest(".hit"); if (!t) { tip.style.display = "none"; return; }
    const r = wrap.getBoundingClientRect(); tip.innerHTML = t.dataset.t.replace(/\n/g, "<br>"); tip.style.display = "block";
    tip.style.left = (e.clientX - r.left + 12) + "px"; tip.style.top = (e.clientY - r.top + 12) + "px";
  });
  wrap.addEventListener("mouseleave", () => { tip.style.display = "none"; });
}

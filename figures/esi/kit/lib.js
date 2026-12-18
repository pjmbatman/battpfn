// Drawing helpers of the ESI figures; re-exports the kit of Figs 7 and 8 (../../common/lib.js).
export * from "../../common/lib.js";
import { PT, LW, METHOD, T, f, marker, polyline, swatch, textWidth } from "../../common/lib.js";

export const DISP = { "Foundation model": "Pretrained foundation model", "Foundation model, fine-tuned": "Fine-tuned foundation model" };
export const DN = m => DISP[m] ?? m;
export const tint = (hex, a) => { const c = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)); return "#" + c.map(v => Math.round(255 - (255 - v) * a).toString(16).padStart(2, "0")).join(""); };
export const BANDC = b => METHOD[b].band || tint(METHOD[b].col, 0.3);
export const DASH = { h: "0.7 0.6", eol: "1.2 0.8", fut: "0.25 0.75" };
export const niceStep = (span, n) => { const r = span / n, p = 10 ** Math.floor(Math.log10(r)), m = r / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; };
export const xTicks = (X, py1, vals, lab) => vals.map(v => `<path d="M${f(X(v))},${f(py1)}v0.8" stroke="#000" stroke-width="${f(LW.axis)}"/>` + (lab ? T(X(v), py1 + 3.4, lab(v), { anchor: "middle" }) : "")).join("");
export const tickLab = v => v === 0 ? "0" : (Math.abs(v) < 0.1 ? String(+v.toPrecision(2)).replace(/^0\./, ".") : String(+v.toPrecision(2)));
export const head = (x, y, c) => `<path class="ah" d="M${f(x - 1.0)},${f(y - 0.6)}L${f(x)},${f(y)}L${f(x - 1.0)},${f(y + 0.6)}" fill="none" stroke="${c}" stroke-width="${f(0.8 * PT)}"/>`;
export const KSH = ["#A9C4E8", "#7FA6DA", "#5585C6", "#2F69B5", "#174A8F"];
export const REFC = "#9aa3ad";
export const refLine = (x0, y0, x1, y1) => `<path class="ref" d="M${f(x0)},${f(y0)}L${f(x1)},${f(y1)}" stroke="#8a8f96" stroke-width="${f(LW.axis)}" stroke-dasharray="0.35 0.6"/>`;
export const SW = 5.0;
export const LEG = {
  method: name => (x, y) => swatch(name, x, y, { len: SW }),
  line: (c, w, dash = "") => (x, y) => polyline([[x, y], [x + SW, y]], c, { w, dash, cls: "sw" }),
  lineMk: (c, mk, fill, dash = "") => (x, y) => polyline([[x, y], [x + SW, y]], c, { dash, cls: "sw" }) + marker(mk, x + SW / 2, y, c, fill),
  measured: () => (x, y) => polyline([[x, y], [x + SW, y]], "#000", { w: 1.5 * PT, cls: "sw" }),
  future: () => (x, y) => polyline([[x, y], [x + SW, y]], "#000", { w: 1.1 * PT, dash: DASH.fut, cls: "sw" }),
  band: () => (x, y) => `<rect x="${f(x)}" y="${f(y - 1.0)}" width="${f(SW)}" height="2.0" fill="#d9dde2"/>` + polyline([[x, y], [x + SW, y]], "#55595e", { cls: "sw" }),
  eolPred: () => (x, y) => `<path class="sw" d="M${f(x)},${f(y)}H${f(x + SW)}" stroke="#55595e" stroke-width="${f(1.3 * PT)}"/><path d="M${f(x + SW / 2)},${f(y - 0.9)}v1.8" stroke="#55595e" stroke-width="${f(1.0 * PT)}"/>`,
  eolLine: () => (x, y) => `<path class="sw" d="M${f(x)},${f(y)}H${f(x + SW)}" stroke="#000" stroke-width="${f(LW.thin)}" stroke-dasharray="${DASH.eol}"/>`,
  start: () => (x, y) => `<path class="sw" d="M${f(x + SW / 2)},${f(y - 1.3)}V${f(y + 1.3)}" stroke="#000" stroke-width="${f(LW.thin)}" stroke-dasharray="${DASH.h}"/>`,
  ci: () => (x, y) => `<path class="sw" d="M${f(x + SW / 2)},${f(y - 1.2)}V${f(y + 1.2)}" stroke="#55595e" stroke-width="${f(LW.thin)}"/>`,
  ref: () => (x, y) => `<path class="sw" d="M${f(x)},${f(y)}H${f(x + SW)}" stroke="#8a8f96" stroke-width="${f(LW.axis)}" stroke-dasharray="0.35 0.6"/>`,
};
export function legendBand(items, x0, x1, y, { rows = 3, tg = 1.4, pitch = 3.6, maxGap = 14 } = {}) {
  const nc = Math.ceil(items.length / rows), cw = [];
  for (let j = 0; j < nc; j++) cw.push(SW + tg + Math.max(...items.slice(j * rows, (j + 1) * rows).map(o => textWidth(o.label, 7))));
  const gap = Math.min(maxGap, ((x1 - x0) - cw.reduce((a, b) => a + b, 0)) / Math.max(nc - 1, 1));
  const tot = cw.reduce((a, b) => a + b, 0) + gap * (nc - 1);
  let x = x0 + Math.max(0, ((x1 - x0) - tot) / 2), out = "";
  cw.forEach((w, j) => { items.slice(j * rows, (j + 1) * rows).forEach((o, r) => { const yy = y + r * pitch;
    out += `<g class="own">${o.draw(x, yy - 0.85)}${T(x + SW + tg, yy, o.label)}</g>`; }); x += w + gap; });
  return out;
}

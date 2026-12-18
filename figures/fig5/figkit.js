// Drawing kit of Fig 5 (units, colours, text, axes, layout check).
import * as THREE from "../common/vendor/three.module.min.js";

export const PT = 0.3528;
export const LW = { axis: 0.5 * PT, thin: 0.75 * PT, data: 1.0 * PT, thick: 1.25 * PT, grid: 0.3 * PT };
export const FONT = '"Liberation Sans", Arial, sans-serif';
export const INK = "#000";
export const C = {
  pfn: "#1F5EAD", band: "#A8C7EB", band0: "#d9e6f5", syn: "#6150D6", real: "#EB6933", realSeen: "#F2A57E",
  grid: "#e3e6ea", sep: "#9aa3ad",
  fam: { NMC: "#2F6DB5", NCA: "#2BA37A", LFP: "#C8962E", LCO: "#B5539A", Na: "#E0662F" },
};
export const DASH = { h: "0.7 0.6", eol: "1.2 0.8", truth: "0.25 0.75", k0: "0.9 0.5", alt: "1.4 0.7" };
export const METH = {
  "BattPFN": { c: C.pfn, shape: "circle", hollow: false },
  "Synthetic-data model": { c: C.syn, shape: "diamond", hollow: true },
  "Synthetic-data model, fine-tuned": { c: C.syn, shape: "diamond", hollow: false },
  "Real-data model": { c: C.real, shape: "square", hollow: true },
  "Real-data model, fine-tuned": { c: C.real, shape: "square", hollow: false },
  "Real-data model (same chemistry seen)": { c: C.realSeen, shape: "square", hollow: false },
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
export function T(x, y, s, { size = 7, anchor = "start", rot = 0, fill = INK } = {}) {
  const tr = rot ? ` transform="rotate(${rot} ${f(x)} ${f(y)})"` : "";
  return `<text x="${f(x)}" y="${f(y)}" font-size="${f(size * PT)}" text-anchor="${anchor}" fill="${fill}"${tr}>${rich(s, size)}</text>`;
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
export function logMinor(lo, hi, major) {
  const out = []; for (let e = Math.floor(Math.log10(lo)); e < Math.ceil(Math.log10(hi)); e++) for (let m = 2; m <= 9; m++) {
    const v = m * 10 ** e; if (v > lo && v < hi && !major.some(([u]) => Math.abs(u - v) < 1e-12)) out.push(v);
  }
  return out;
}
export function logRange(vals, padLo = 1.3, padHi = 1.3, minRatio = 1) {
  const v = vals.filter(x => x != null && x > 0); let lo = Math.min(...v) / padLo, hi = Math.max(...v) * padHi;
  if (hi / lo < minRatio) { const g = Math.sqrt(lo * hi), s = Math.sqrt(minRatio); lo = g / s; hi = g * s; }
  return [lo, hi];
}
export function axes(X, Y, px0, px1, py0, py1, { xt = [], yt = [], xl = "", yl = "", ylx = 6.3, ylab = true, minor = [], yminor = [] } = {}) {
  let s = `<path class="ax" d="M${f(px0)},${f(py0)}V${f(py1)}H${f(px1)}" fill="none" stroke="#000" stroke-width="${f(LW.axis)}"/>`;
  for (const [v, t] of xt) s += `<path d="M${f(X(v))},${f(py1)}v0.8" stroke="#000" stroke-width="${f(LW.axis)}"/>` + (t ? T(X(v), py1 + 3.3, t, { anchor: "middle" }) : "");
  for (const v of minor) s += `<path d="M${f(X(v))},${f(py1)}v0.45" stroke="#000" stroke-width="${f(LW.grid)}"/>`;
  for (const [v, t] of yt) s += `<path d="M${f(px0)},${f(Y(v))}h-0.8" stroke="#000" stroke-width="${f(LW.axis)}"/>` + (t && ylab ? T(px0 - 1.3, Y(v) + 0.85, t, { anchor: "end" }) : "");
  for (const v of yminor) s += `<path d="M${f(px0)},${f(Y(v))}h-0.45" stroke="#000" stroke-width="${f(LW.grid)}"/>`;
  if (xl) s += T((px0 + px1) / 2, py1 + 6.6, xl, { anchor: "middle" });
  if (yl) s += T(px0 - ylx, (py0 + py1) / 2, yl, { anchor: "middle", rot: -90 });
  return s;
}
export function swatch(kind, x, y, w, o = {}) {
  if (kind === "line") return line([[x, y], [x + w, y]], o.c || INK, o.w || LW.data, { dash: o.dash || "", cls: "sw" });
  if (kind === "band") return `<rect x="${f(x)}" y="${f(y - 0.95)}" width="${f(w)}" height="1.9" fill="${o.fill}"/>` + line([[x, y], [x + w, y]], o.c, o.w || LW.data, { dash: o.dash || "", cls: "sw" });
  if (kind === "tick") return line([[x + w / 2, y - 1.2], [x + w / 2, y + 1.2]], o.c || INK, o.w || LW.thick, { cls: "sw", cap: "butt" });
  if (kind === "dots") return [0.2, 0.5, 0.8].map((u, i) => `<circle cx="${f(x + u * w)}" cy="${f(y + (i - 1) * 0.35)}" r="0.36" fill="${o.c}" fill-opacity="0.55"/>`).join("");
  if (kind === "vline") return line([[x + w / 2, y - 1.3], [x + w / 2, y + 1.3]], INK, LW.axis, { dash: o.dash, cls: "sw" });
  if (kind === "meth") { const m = METH[o.m]; return (o.line ? line([[x, y], [x + w, y]], m.c, LW.data, { cls: "sw" }) : "") + marker(m.shape, x + w / 2, y, o.r || 0.6, m.c, m.hollow, "sw"); }
  if (kind === "ci") return `<rect x="${f(x)}" y="${f(y - 0.5)}" width="${f(w * 0.5)}" height="1.0" rx="0.3" fill="${C.band}"/>` + line([[x + w * 0.62, y], [x + w, y]], INK, LW.thin, { cls: "sw", cap: "butt" });
  return "";
}
export function legendGrid(items, x0, x1, y0, { sw = 4.4, gapT = 1.4, gapC = 3.6, dy = 3.5, align = "center" } = {}) {
  for (let rows = 1; rows <= items.length; rows++) {
    const cols = Math.ceil(items.length / rows), colW = [];
    for (let j = 0; j < cols; j++) colW.push(sw + gapT + Math.max(...items.filter((_, i) => Math.floor(i / rows) === j).map(it => measure(it[2]))));
    const tot = colW.reduce((s, v) => s + v, 0) + gapC * (cols - 1);
    if (tot > x1 - x0 && rows < items.length) continue;
    let x = align === "center" ? (x0 + x1 - tot) / 2 : x0, s = "";
    colW.forEach((w, j) => { items.forEach((it, i) => { if (Math.floor(i / rows) !== j) return; const y = y0 + (i % rows) * dy;
      s += swatch(it[0], x, y - 0.85, sw, it[1]) + T(x + sw + gapT, y, it[2]); }); x += w + gapC; });
    return { svg: s, rows, bottom: y0 + (rows - 1) * dy, width: tot };
  }
}

export function satinLayer() {
  const icons = [], OBST = [];
  const EL = 40 * Math.PI / 180, sE = Math.sin(EL), cE = Math.cos(EL);
  return {
    OBST,
    cell(cx, yb, fams, { r = 0.72, h = 1.95, id = "cyl" } = {}) {
      icons.push({ cx, yb, fams, r, h });
      const top = yb - h * cE - 2 * r * sE;
      OBST.push({ id, x0: cx - r, y0: top, x1: cx + r, y1: yb });
      return { top, w: 2 * r, h: yb - top };
    },
    render(W, H) {
      if (!icons.length) return "";
      const DPI = 600, zFor = (yS, Y) => (yS + Y * cE) / sE;
      const PXW = Math.round(W / 25.4 * DPI), PXH = Math.round(H / 25.4 * DPI);
      const canvas = document.createElement("canvas"); canvas.width = PXW; canvas.height = PXH;
      const rnd = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
      rnd.setPixelRatio(1); rnd.setSize(PXW, PXH, false);
      rnd.outputColorSpace = THREE.SRGBColorSpace; rnd.toneMapping = THREE.NeutralToneMapping; rnd.toneMappingExposure = 1.0;
      rnd.shadowMap.enabled = true; rnd.shadowMap.type = THREE.PCFSoftShadowMap; rnd.setClearColor(0xffffff, 0);
      const S = new THREE.Scene();
      {
        const es = new THREE.Scene();
        es.add(new THREE.Mesh(new THREE.SphereGeometry(50, 48, 24), new THREE.ShaderMaterial({ side: THREE.BackSide,
          vertexShader: "varying vec3 p; void main(){p=normalize(position); gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
          fragmentShader: "varying vec3 p; void main(){float t=clamp(p.y*0.5+0.5,0.,1.); vec3 c=mix(vec3(0.66,0.68,0.72),vec3(1.0),smoothstep(0.25,0.95,t)); gl_FragColor=vec4(c,1.);}" })));
        const box = (w, h, pos, I) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(I, I, I), side: THREE.DoubleSide })); m.position.copy(pos); m.lookAt(0, 0, 0); es.add(m); };
        box(30, 18, new THREE.Vector3(-20, 30, 20), 2.4); box(20, 30, new THREE.Vector3(30, 10, -10), 1.2);
        S.environment = new THREE.PMREMGenerator(rnd).fromScene(es, 0.04).texture; S.environmentIntensity = 0.55;
      }
      const Zc = (H / 2) / sE, TGT = new THREE.Vector3(W / 2, 0, Zc);
      const cam = new THREE.OrthographicCamera(-W / 2, W / 2, H / 2, -H / 2, 1, 2000);
      cam.position.set(W / 2, 600 * sE, Zc + 600 * cE); cam.lookAt(TGT); cam.updateMatrixWorld(); cam.updateProjectionMatrix();
      {
        const key = new THREE.DirectionalLight(0xffffff, 1.55);
        key.position.set(TGT.x - 60, 260, TGT.z + 170); key.target.position.copy(TGT);
        key.castShadow = true; key.shadow.mapSize.set(4096, 4096); key.shadow.radius = 14; key.shadow.blurSamples = 32; key.shadow.bias = -0.0003;
        const s = key.shadow.camera; s.left = -140; s.right = 140; s.top = 140; s.bottom = -140; s.near = 10; s.far = 500;
        S.add(key, key.target);
        const fill = new THREE.DirectionalLight(0xffffff, 0.35); fill.position.set(TGT.x + 120, 60, TGT.z + 60); fill.target.position.copy(TGT); S.add(fill, fill.target);
        S.add(new THREE.HemisphereLight(0xffffff, 0xb9c1cc, 0.55));
        const g = new THREE.Mesh(new THREE.PlaneGeometry(800, 800), new THREE.ShadowMaterial({ opacity: 0.12 }));
        g.rotation.x = -Math.PI / 2; g.position.set(W / 2, 0, Zc); g.receiveShadow = true; S.add(g);
      }
      const MAT = (hex, o = {}) => new THREE.MeshPhysicalMaterial(Object.assign({ color: new THREE.Color(hex), roughness: 0.52, metalness: 0, clearcoat: 0.12, clearcoatRoughness: 0.45 }, o));
      const add = (geo, mat, x, y, z) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = true; m.receiveShadow = true; S.add(m); return m; };
      for (const { cx, yb, fams, r, h } of icons) {
        const fl = r * 0.14, prof = [new THREE.Vector2(0.0001, 0)];
        for (let i = 0; i <= 8; i++) { const a = -Math.PI / 2 + i / 8 * Math.PI / 2; prof.push(new THREE.Vector2(r - fl + fl * Math.cos(a), fl + fl * Math.sin(a))); }
        for (let i = 0; i <= 8; i++) { const a = i / 8 * Math.PI / 2; prof.push(new THREE.Vector2(r - fl + fl * Math.cos(a), h - fl + fl * Math.sin(a))); }
        prof.push(new THREE.Vector2(0.0001, h));
        const z = zFor(yb, 0) - r, body = C.fam[fams[0]];
        add(new THREE.LatheGeometry(prof, 96), MAT(body, { roughness: 0.45, clearcoat: 0.25 }), cx, 0, z);
        if (fams[1]) add(new THREE.CylinderGeometry(r * 1.004, r * 1.004, h * 0.5 - fl, 96, 1, true), MAT(C.fam[fams[1]], { roughness: 0.45, clearcoat: 0.25 }), cx, h * 0.75 - fl / 2, z);
        const cap = add(new THREE.CylinderGeometry(r * 0.36, r * 0.4, h * 0.05, 48), MAT("#d6dadf", { roughness: 0.35 }), cx, h + h * 0.022, z); cap.receiveShadow = false;
        const ring = new THREE.Mesh(new THREE.TorusGeometry(r * 0.8, r * 0.035, 12, 96), MAT("#c3c8cf", { roughness: 0.4 }));
        ring.rotation.x = Math.PI / 2; ring.position.set(cx, h - 0.02, z); S.add(ring);
      }
      rnd.render(S, cam);
      const url = canvas.toDataURL("image/png"); rnd.dispose();
      return `<image x="0" y="0" width="${W}" height="${H}" preserveAspectRatio="none" href="${url}"/>`;
    },
  };
}

export function layoutCheck(sv, W, H, OBST = []) {
  const inv = sv.getScreenCTM().inverse();
  const texts = [...sv.querySelectorAll("text")].filter(t => t.textContent.trim()).map(t => {
    const b = t.getBBox(), fs = +t.getAttribute("font-size");
    const y0 = b.y + 0.16 * fs, y1 = b.y + b.height - (/[gjpqy(),|]/.test(t.textContent) ? 0 : 0.17 * fs);
    const m = inv.multiply(t.getScreenCTM());
    const pts = [[b.x, y0], [b.x + b.width, y0], [b.x, y1], [b.x + b.width, y1]].map(([x, y]) => { const p = new DOMPoint(x, y).matrixTransform(m); return [p.x, p.y]; });
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    return { s: t.textContent, b: { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys) }, loc: { x0: b.x, x1: b.x + b.width, y0, y1 }, toLoc: m.inverse() };
  });
  const grow = (b, m) => ({ x0: b.x0 - m, y0: b.y0 - m, x1: b.x1 + m, y1: b.y1 + m });
  const ov = (a, b) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
  const issues = [];
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) if (ov(grow(texts[i].b, 0.5), grow(texts[j].b, 0.5))) issues.push(`TEXT/TEXT "${texts[i].s}" x "${texts[j].s}" @${texts[i].b.x0.toFixed(1)},${texts[i].b.y0.toFixed(1)}`);
  [...sv.querySelectorAll("path.crv, path.wh, path.ax, path.ref, rect.ci")].forEach(p => {
    const cls = p.getAttribute("class"), m = 0.5, pts = [];
    if (p.tagName === "rect") { const x = +p.getAttribute("x"), y = +p.getAttribute("y"), w = +p.getAttribute("width"), h = +p.getAttribute("height");
      for (let s = 0; s <= w; s += 0.2) { pts.push({ x: x + s, y }); pts.push({ x: x + s, y: y + h }); } }
    else { const L = p.getTotalLength(); for (let s = 0; s <= L; s += 0.25) pts.push(p.getPointAtLength(s)); }
    const cp = p.getAttribute("clip-path"); let clipR = null;
    if (cp) { const r = sv.querySelector(cp.slice(4, -1) + " rect"); if (r) clipR = { x0: +r.getAttribute("x"), y0: +r.getAttribute("y"), x1: +r.getAttribute("x") + +r.getAttribute("width"), y1: +r.getAttribute("y") + +r.getAttribute("height") }; }
    const vis = clipR ? pts.filter(q => q.x >= clipR.x0 && q.x <= clipR.x1 && q.y >= clipR.y0 && q.y <= clipR.y1) : pts;
    texts.forEach(o => {
      const mm = cls === "ax" ? 0.3 : m, bb = grow(o.b, mm + 0.5); if (!vis.some(q => q.x > bb.x0 && q.x < bb.x1 && q.y > bb.y0 && q.y < bb.y1)) return;
      if (vis.some(q => { const u = new DOMPoint(q.x, q.y).matrixTransform(o.toLoc); return u.x > o.loc.x0 - mm && u.x < o.loc.x1 + mm && u.y > o.loc.y0 - mm && u.y < o.loc.y1 + mm; })) issues.push(`TEXT/${cls} "${o.s}" @${o.b.x0.toFixed(1)},${o.b.y0.toFixed(1)}`);
    });
  });
  [...sv.querySelectorAll(".mk")].forEach(e => { const b = e.getBBox(), r = { x0: b.x, y0: b.y, x1: b.x + b.width, y1: b.y + b.height };
    texts.forEach(o => { if (ov(grow(o.b, 0.5), r)) issues.push(`TEXT/marker "${o.s}"`); }); });
  OBST.forEach(ob => texts.forEach(o => { if (ov(grow(o.b, 0.4), ob)) issues.push(`TEXT/${ob.id} "${o.s}"`); }));
  for (let i = 0; i < OBST.length; i++) for (let j = i + 1; j < OBST.length; j++) if (ov(grow(OBST[i], 0.2), OBST[j])) issues.push(`ICON/ICON ${OBST[i].id} x ${OBST[j].id}`);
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

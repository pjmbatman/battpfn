// Small pictograms drawn with three.js (reference-cell tray, lock) used in Figs 7 and 8.
import * as THREE from "./vendor/three.module.min.js";

const DPI = 600, MM = 25.4, SS = 1;
const px = mm => Math.round(mm / MM * DPI);
const col = h => new THREE.Color(h);
export const matte = (c, o = {}) => new THREE.MeshStandardMaterial(Object.assign({ color: col(c), roughness: 0.55, metalness: 0 }, o));
const satin = (c, o = {}) => new THREE.MeshPhysicalMaterial(Object.assign({ color: col(c), roughness: 0.42, metalness: 0, clearcoat: 0.15, clearcoatRoughness: 0.5 }, o));

function studioEnv(renderer) {
  const s = new THREE.Scene();
  s.add(new THREE.Mesh(new THREE.SphereGeometry(50, 48, 24), new THREE.ShaderMaterial({
    side: THREE.BackSide,
    vertexShader: "varying vec3 p; void main(){ p = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }",
    fragmentShader: "varying vec3 p; void main(){ float t = clamp(p.y*0.5+0.5,0.,1.); vec3 c = mix(vec3(0.70,0.72,0.75), vec3(1.0), smoothstep(0.2,0.9,t)); gl_FragColor = vec4(c,1.); }"
  })));
  const box = (w, h, pos, I) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(I, I, I), side: THREE.DoubleSide })); m.position.copy(pos); m.lookAt(0, 0, 0); s.add(m); };
  box(36, 24, new THREE.Vector3(-22, 30, 22), 1.8);
  box(24, 30, new THREE.Vector3(30, 12, 6), 1.0);
  const pm = new THREE.PMREMGenerator(renderer);
  return pm.fromScene(s, 0.04).texture;
}

export function stage(wmm, hmm, opt = {}) {
  const W = px(wmm) * SS, H = px(hmm) * SS;
  const canvas = document.createElement("canvas"); canvas.width = W; canvas.height = H;
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  r.setPixelRatio(1); r.setSize(W, H, false);
  r.outputColorSpace = THREE.SRGBColorSpace; r.toneMapping = THREE.NeutralToneMapping; r.toneMappingExposure = opt.exposure ?? 1.0;
  r.shadowMap.enabled = true; r.shadowMap.type = THREE.VSMShadowMap;
  r.setClearColor(0xffffff, 0);
  const scene = new THREE.Scene(); scene.environment = studioEnv(r); scene.environmentIntensity = opt.envI ?? 0.75;
  const aspect = W / H, vs = opt.view ?? 6;
  const cam = new THREE.OrthographicCamera(-vs * aspect / 2, vs * aspect / 2, vs / 2, -vs / 2, 0.1, 300);
  const az = (opt.az ?? 30) * Math.PI / 180, el = (opt.el ?? 28) * Math.PI / 180, R = 80;
  const t = opt.target ?? [0, 0, 0], tgt = new THREE.Vector3(...t);
  cam.position.set(tgt.x + R * Math.cos(el) * Math.sin(az), tgt.y + R * Math.sin(el), tgt.z + R * Math.cos(el) * Math.cos(az));
  cam.lookAt(tgt); cam.updateMatrixWorld(); cam.updateProjectionMatrix();
  const key = new THREE.DirectionalLight(0xffffff, opt.key ?? 1.55);
  const kd = opt.keyDir ?? [-7, 20, 11];
  key.position.set(tgt.x + kd[0], tgt.y + kd[1], tgt.z + kd[2]); key.target.position.copy(tgt);
  key.castShadow = true; key.shadow.mapSize.set(4096, 4096); key.shadow.radius = opt.shR ?? 14; key.shadow.blurSamples = 25; key.shadow.bias = -0.0003;
  const sc = key.shadow.camera, ext = opt.shExt ?? vs * 1.6; sc.left = -ext; sc.right = ext; sc.top = ext; sc.bottom = -ext; sc.near = 1; sc.far = 120;
  scene.add(key, key.target);
  const fill = new THREE.DirectionalLight(0xffffff, opt.fill ?? 0.35); fill.position.set(tgt.x + 12, tgt.y + 6, tgt.z + 14); scene.add(fill);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xc4cad2, opt.hemi ?? 0.55));
  if (opt.ground !== false) {
    const g = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.ShadowMaterial({ opacity: opt.shadow ?? 0.14 }));
    g.rotation.x = -Math.PI / 2; g.position.y = opt.groundY ?? 0; g.receiveShadow = true; scene.add(g);
  }
  if (opt.backdropZ != null) {
    const g = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.ShadowMaterial({ opacity: opt.shadow ?? 0.14 }));
    g.position.z = opt.backdropZ; g.receiveShadow = true; scene.add(g);
  }
  const project = (x, y, z) => { const v = new THREE.Vector3(x, y, z).project(cam); return [(v.x + 1) / 2 * W / SS, (1 - v.y) / 2 * H / SS]; };
  const done = () => {
    scene.traverse(o => { if (o.isMesh && !o.material.isShadowMaterial) { if (o.userData.noShadow !== true) o.castShadow = true; o.receiveShadow = true; } });
    r.render(scene, cam);
    let url;
    if (SS === 1) url = canvas.toDataURL("image/png");
    else { const c2 = document.createElement("canvas"); c2.width = W / SS; c2.height = H / SS; const x = c2.getContext("2d"); x.imageSmoothingQuality = "high"; x.drawImage(canvas, 0, 0, c2.width, c2.height); url = c2.toDataURL("image/png"); }
    const cv = document.createElement("canvas"); cv.width = W; cv.height = H; cv.getContext("2d").drawImage(canvas, 0, 0);
    r.dispose();
    return { url, w: W / SS, h: H / SS, project, canvas: cv };
  };
  return { scene, cam, done, project };
}

export function rbox(w, h, d, r) {
  r = Math.min(r, w / 2 - 1e-3, d / 2 - 1e-3);
  const s = new THREE.Shape(), x = -w / 2 + r, y = -d / 2 + r, W = w - 2 * r, D = d - 2 * r;
  s.moveTo(x, y - r); s.lineTo(x + W, y - r); s.quadraticCurveTo(x + W + r, y - r, x + W + r, y); s.lineTo(x + W + r, y + D);
  s.quadraticCurveTo(x + W + r, y + D + r, x + W, y + D + r); s.lineTo(x, y + D + r); s.quadraticCurveTo(x - r, y + D + r, x - r, y + D); s.lineTo(x - r, y);
  s.quadraticCurveTo(x - r, y - r, x, y - r);
  const bev = Math.min(r * 0.6, h * 0.42);
  const g = new THREE.ExtrudeGeometry(s, { depth: Math.max(1e-3, h - 2 * bev), bevelEnabled: true, bevelThickness: bev, bevelSize: bev * 0.8, bevelSegments: 5, curveSegments: 10 });
  g.rotateX(-Math.PI / 2); g.translate(0, -(h - 2 * bev) / 2, 0); g.computeVertexNormals();
  return g;
}
const mesh = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); return o; };
const tube = (pts, r, m) => new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, false, "centripetal"), Math.max(24, pts.length * 3), r, 10, false), m);

export function priorScene(wmm, hmm, P, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: 9, az: 0, el: 46, target: [0, 0.3, 0], shadow: 0.12, shR: 10 }, opt));
  const S = st.scene;
  const TOP0 = 0.16, TOP1 = TOP0 + 0.12;
  for (let i = 2; i >= 0; i--)
    S.add(mesh(rbox(P.outer.w, 0.16, P.outer.d, 0.34), matte(i ? "#e1e5ea" : "#e9ecf0", { roughness: 0.7 }), P.outer.x + 0.14 * i, TOP0 / 2 - 0.24 * i, P.outer.z - 0.12 * i));
  for (let i = 2; i >= 0; i--) {
    const h = 0.12 - 0.025 * i;
    S.add(mesh(rbox(P.inner.w, h, P.inner.d, 0.28), matte(i ? "#eff1f4" : "#f8f9fa", { roughness: 0.7 }), P.inner.x + 0.16 * i, TOP0 + h / 2, P.inner.z - 0.2 * i));
  }
  for (const m of P.mats || []) S.add(mesh(rbox(m.w, 0.025, m.d, 0.22), matte(m.color, { roughness: 0.75 }), m.x, TOP1 + 0.0125, m.z));
  const sph = new THREE.SphereGeometry(1, 48, 32);
  for (const n of P.nodes) {
    const m = mesh(sph, n.observed ? satin("#7b8794") : satin("#fbfbfc", { roughness: 0.5 }), n.x, n.top + n.r, n.z); m.scale.setScalar(n.r); S.add(m);
    if (!n.observed) { const ring = mesh(new THREE.TorusGeometry(n.r, n.r * 0.06, 12, 64), satin("#9aa4ae"), n.x, n.top + n.r, n.z); ring.rotation.x = Math.PI / 2; ring.userData.noShadow = true; S.add(ring); }
  }
  const tilt = P.tilt, ct = Math.cos(tilt), stt = Math.sin(tilt);
  const panelAt = (x, zc, Hp) => ({ x, y0: TOP1 + 0.025 + Hp / 2 * ct + 0.03, zc });
  const toWorld = (pa, lx, ly, lz) => [pa.x + lx, pa.y0 + ly * ct + lz * stt, pa.zc - ly * stt + lz * ct];
  const mPanel = satin("#eef1f4", { roughness: 0.6 }), mPos = satin("#b9c3ce"), mNeg = satin("#7d8894"), mLi = satin("#4f7fc4");
  const blocks = [];
  for (const b of P.blocks) {
    const pa = panelAt(b.x, P.chainZ, P.blockH); blocks.push(pa);
    const g = new THREE.Group();
    const pn = mesh(rbox(P.blockW, 0.07, P.blockH, 0.09), mPanel); pn.rotation.x = Math.PI / 2; g.add(pn);
    const W = P.blockW - 0.22, x0 = -W / 2, bh = P.barH;
    const bar = (s, Lr, m, ly) => { const o = mesh(rbox(Math.max(0.06, Lr * W), bh * 0.9, bh, 0.05), m, x0 + (s + Lr / 2) * W, ly, 0.035 + bh * 0.45); o.rotation.x = Math.PI / 2; g.add(o); };
    bar(b.pos[0], b.pos[1], mPos, P.barY[0]); bar(b.li[0], b.li[1], mLi, P.barY[1]); bar(b.neg[0], b.neg[1], mNeg, P.barY[2]);
    g.rotation.x = -tilt; g.position.set(pa.x, pa.y0, pa.zc); S.add(g);
  }
  const mTile = satin("#fcfcfd", { roughness: 0.5 }), mFut = satin("#eceff2", { roughness: 0.55 }), mInk = matte("#2b3036", { roughness: 0.45 });
  const tiles = [];
  for (const t of P.tiles) {
    const pa = panelAt(t.x, P.tileZ, P.tileH); tiles.push(pa);
    const g = new THREE.Group();
    const slab = mesh(rbox(P.tileW, 0.07, P.tileH, 0.08), t.future ? mFut : mTile); slab.rotation.x = Math.PI / 2; g.add(slab);
    if (!t.future) {
      const pts = [];
      for (let i = 0; i <= 60; i++) { const u = i / 60, v = t.a1 * Math.exp(-(((u - 0.3 - t.sh) / 0.075) ** 2)) + t.a2 * Math.exp(-(((u - 0.68 - t.sh) / 0.09) ** 2));
        pts.push(new THREE.Vector3((u - 0.5) * P.tileW * 0.78, -P.tileH * 0.32 + v * P.tileH * 0.6, 0.045)); }
      g.add(tube(pts, 0.024, mInk));
    }
    g.rotation.x = -tilt; g.position.set(pa.x, pa.y0, pa.zc); S.add(g);
  }
  const out = st.done(); out.TOP0 = TOP0; out.TOP1 = TOP1;
  out.blockPt = (i, lx, ly, lz = 0.05) => toWorld(blocks[i], lx, ly, lz);
  out.tilePt = (i, lx, ly, lz = 0.05) => toWorld(tiles[i], lx, ly, lz);
  return out;
}

export function cardStack(wmm, hmm, n, opt = {}) {
  const CW = opt.cw, CH = opt.ch, T = 0.09, dx = opt.dx ?? 0.12, dy = opt.dy ?? 0.12, dz = 0.3;
  const cx = -(n - 1) * dx / 2 - 0.08, cy = -(n - 1) * dy / 2 + 0.1;
  const st = stage(wmm, hmm, Object.assign({ view: hmm / 10, az: 0, el: 0, target: [0, 0, 0], ground: false, backdropZ: -dz * (n - 1) - 0.3, shadow: 0.12, keyDir: [-3, 5, 20], shR: 12 }, opt));
  const S = st.scene;
  for (let i = n - 1; i >= 0; i--) {
    const m = mesh(rbox(CW, T, CH, 0.22), satin(i ? "#eef0f3" : "#fdfdfd", { roughness: 0.6 }), cx + i * dx, cy + i * dy, -i * dz);
    m.rotation.x = Math.PI / 2; S.add(m);
    if (opt.tabs && i > 0) {}
  }
  const out = st.done();
  const a = out.project(cx - CW / 2, cy + CH / 2, T / 2), b = out.project(cx + CW / 2, cy - CH / 2, T / 2);
  out.face = [a[0], a[1], b[0], b[1]];
  return out;
}

export function moduleScene(wmm, hmm, rows, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: 3.55, az: 16, el: 34, target: [0.15, 0.55, 0], shadow: 0.13, shR: 10 }, opt));
  const S = st.scene;
  const groups = [1, 3, 4], tw = 0.3, gap = 0.08, ggap = 0.3, rp = 0.42;
  const xs = []; let x = 0;
  groups.forEach((n, gi) => { for (let j = 0; j < n; j++) { xs.push([x, gi]); x += tw + (j < n - 1 ? gap : 0); } x += ggap; });
  const gw = xs[xs.length - 1][0] + tw; const xoff = -gw / 2 + tw / 2;
  const nr = rows.length, PW = gw + 0.62, PD = 4 * rp + 0.5, LH = 0.075, LG = 0.055, NL = 8;
  const zr = r => -((nr - 1) * rp) / 2 + r * rp + (opt.zShift ?? 0);
  for (let l = 0; l < NL; l++) {
    const top = l === NL - 1;
    S.add(mesh(rbox(PW, LH, PD, 0.16), top ? satin("#dbe6f5", { roughness: 0.5 }) : satin(l % 2 ? "#eceff3" : "#e2e7ed", { roughness: 0.55 }), 0, LH / 2 + l * (LH + LG), 0));
    if (!top) S.add(mesh(rbox(PW - 0.1, LG + 0.01, PD - 0.1, 0.12), satin("#1F5EAD", { roughness: 0.5 }), 0, LH + LG / 2 + l * (LH + LG), 0));
  }
  const ytop = NL * (LH + LG) - LG;
  const band = satin("#8fb0de", { roughness: 0.5 });
  const ci = opt.col ?? 2;
  S.add(mesh(rbox(tw + 0.14, 0.02, (nr - 1) * rp + tw + 0.14, 0.09), band, xs[ci][0] + xoff, ytop + 0.01, zr(0) + (nr - 1) * rp / 2));
  S.add(mesh(rbox(gw + 0.14, 0.021, tw + 0.14, 0.09), band, 0, ytop + 0.0105, zr(0)));
  const mCtx = satin("#b3bbc4"), mQ = satin("#2d333a", { roughness: 0.5 }), mE = satin("#ffffff", { roughness: 0.55 });
  rows.forEach((role, r) => xs.forEach(([xx, gi]) => {
    const empty = role === "q" && gi === 2;
    const h = empty ? 0.05 : 0.13;
    S.add(mesh(rbox(tw, h, tw, 0.07), empty ? mE : role === "q" ? mQ : mCtx, xx + xoff, ytop + 0.02 + h / 2, zr(r)));
  }));
  const out = st.done();
  out.colX = xs.map(([xx]) => xx + xoff); out.groups = groups; out.zr = zr; out.ytop = ytop; out.PW = PW; out.PD = PD; out.tw = tw; out.rp = rp;
  return out;
}

export const TOK = { stat: "#30363d", early: "#c6ccd4", soh: "#8fb6e6", hollow: "#7fa6d8", band: "#1F5EAD" };
export function frameGeo(w, h, d, r, t) {
  const sh = (W, D, R) => { const s = new THREE.Shape(), x = -W / 2 + R, y = -D / 2 + R, w2 = W - 2 * R, d2 = D - 2 * R;
    s.moveTo(x, y - R); s.lineTo(x + w2, y - R); s.quadraticCurveTo(x + w2 + R, y - R, x + w2 + R, y); s.lineTo(x + w2 + R, y + d2);
    s.quadraticCurveTo(x + w2 + R, y + d2 + R, x + w2, y + d2 + R); s.lineTo(x, y + d2 + R); s.quadraticCurveTo(x - R, y + d2 + R, x - R, y + d2); s.lineTo(x - R, y);
    s.quadraticCurveTo(x - R, y - R, x, y - R); return s; };
  const o = sh(w, d, r), hole = sh(w - 2 * t, d - 2 * t, Math.max(0.01, r - t));
  o.holes.push(new THREE.Path(hole.getPoints(24)));
  const g = new THREE.ExtrudeGeometry(o, { depth: h, bevelEnabled: false, curveSegments: 10 });
  g.rotateX(-Math.PI / 2); g.translate(0, -h / 2, 0); g.computeVertexNormals(); return g;
}
export function trayScene(wmm, hmm, opt = {}) {
  const train = (opt.mode ?? "train") === "train";
  const st = stage(wmm, hmm, Object.assign({ view: 4.0, az: 0, el: 52, target: [0, 0.5, 0], shadow: 0.06, shR: 16 }, opt));
  const S = st.scene;
  const nS = opt.nS ?? 7, known = opt.known ?? 2;
  const groups = [1, 3, nS], tw = 0.26, tws = 0.38, td = opt.td ?? 0.30, gap = 0.045, ggap = 0.15, rp = opt.rp ?? 0.52, qg = opt.qg ?? 0.26, mg = 0.2;
  const xs = []; let x = 0;
  groups.forEach((n, gi) => { for (let j = 0; j < n; j++) { const w = gi === 0 ? tws : tw; xs.push([x + w / 2, gi, w]); x += w + (j < n - 1 ? gap : 0); } x += ggap; });
  const gw = x - ggap, xoff = -gw / 2 + (opt.xShift ?? 0.04);
  const nr = 3, span = (nr - 1) * rp + qg, PW = gw + 2 * mg + 0.08, PD = span + td + 2 * mg;
  const zr = r => -span / 2 + r * rp + (r === nr - 1 ? qg : 0);
  const LH = 0.07, LG = train ? 0.13 : 0.018, NL = 8, LIFT = train ? 0.36 : 0.0;
  for (let l = 0; l < NL; l++) {
    S.add(mesh(rbox(PW, LH, PD, 0.14), satin(l % 2 ? "#eceff3" : "#e2e7ed", { roughness: 0.55 }), 0, LH / 2 + l * (LH + LG), 0));
    if (l === NL - 1) continue;
    if (!train) S.add(mesh(rbox(PW - 0.06, LG + 0.006, PD - 0.06, 0.12), satin("#1F5EAD", { roughness: 0.5 }), 0, LH + LG / 2 + l * (LH + LG), 0));
    else S.add(mesh(rbox(PW, 0.028, PD, 0.14), satin("#1F5EAD", { roughness: 0.5 }), 0, (l + 1) * (LH + LG) - 0.014, 0));
  }
  const ystack = NL * (LH + LG) - LG;
  const TH = 0.06, yt0 = ystack + (train ? LIFT : 0.0);
  { const tb = mesh(rbox(PW, TH, PD, 0.14), satin(train ? "#f2f3f5" : "#f4f6f9", { roughness: 0.55 }), 0, yt0 + TH / 2, 0); tb.userData.noShadow = train; S.add(tb); }
  const ytop = yt0 + TH;
  if (train) {
    const band = satin(TOK.band, { roughness: 0.5 });
    const ci = opt.col ?? 10, ri = opt.row ?? 0, m = 0.05, bt = 0.024;
    S.add(mesh(frameGeo(xs[ci][2] + 2 * m, 0.03, span + td + 2 * m, 0.07, bt), band, xs[ci][0] + xoff, ytop + 0.015, (zr(0) + zr(nr - 1)) / 2));
    S.add(mesh(frameGeo(gw + 2 * m + 0.02, 0.031, td + 2 * m + 0.02, 0.07, bt), band, xoff + gw / 2, ytop + 0.0155, zr(ri)));
  }
  const acc = satin(train ? "#a3abb4" : "#1d2126", { roughness: 0.5 });
  for (let r = 0; r < nr; r++) S.add(mesh(rbox(0.05, 0.08, td, 0.02), acc, xoff - 0.1, ytop + 0.04, zr(r)));
  const mat = { 0: satin(TOK.stat, { roughness: 0.5 }), 1: satin(TOK.early, { roughness: 0.55 }), 2: satin(TOK.soh, { roughness: 0.5 }) };
  const mH = satin(TOK.hollow, { roughness: 0.5 }), mT = satin("#cddff4", { roughness: 0.55 });
  const fut = [];
  for (let r = 0; r < nr; r++) xs.forEach(([xx, gi, w], j) => {
    const q = r === nr - 1, future = q && gi === 2 && (j - 4) >= known;
    if (future) fut.push([xx + xoff, w]);
    if (future && !train) S.add(mesh(frameGeo(w, 0.05, td, 0.05, 0.03), mH, xx + xoff, ytop + 0.025, zr(r)));
    else { const h = 0.11; S.add(mesh(rbox(w, h, td, 0.05), future ? mT : mat[gi], xx + xoff, ytop + h / 2, zr(r))); }
  });
  const out = st.done();
  out.colX = xs.map(([xx]) => xx + xoff); out.colW = xs.map(a => a[2]); out.groups = groups; out.zr = zr; out.ytop = ytop; out.yt0 = yt0; out.ystack = ystack;
  out.PW = PW; out.PD = PD; out.tw = tw; out.td = td; out.rp = rp; out.col = opt.col ?? 10; out.row = opt.row ?? 0; out.fut = fut; out.LH = LH; out.LG = LG; out.NL = NL;
  return out;
}

const vhMAT = (hex, o = {}) => new THREE.MeshPhysicalMaterial(Object.assign({ color: col(hex), roughness: 0.55, metalness: 0, clearcoat: 0.1, clearcoatRoughness: 0.5 }, o));
function vhBox(w, h, d, r) {
  r = Math.min(r, w / 2 - 1e-3, d / 2 - 1e-3);
  const s = new THREE.Shape(), x = -w / 2 + r, y = -d / 2 + r, W = w - 2 * r, D = d - 2 * r;
  s.moveTo(x, y - r); s.lineTo(x + W, y - r); s.quadraticCurveTo(x + W + r, y - r, x + W + r, y); s.lineTo(x + W + r, y + D);
  s.quadraticCurveTo(x + W + r, y + D + r, x + W, y + D + r); s.lineTo(x, y + D + r); s.quadraticCurveTo(x - r, y + D + r, x - r, y + D); s.lineTo(x - r, y);
  s.quadraticCurveTo(x - r, y - r, x, y - r);
  const bev = Math.min(r * 0.7, h * 0.42);
  const g = new THREE.ExtrudeGeometry(s, { depth: Math.max(1e-3, h - 2 * bev), bevelEnabled: true, bevelThickness: bev, bevelSize: bev * 0.85, bevelSegments: 5, curveSegments: 10 });
  g.rotateX(-Math.PI / 2); g.translate(0, -(h - 2 * bev) / 2, 0); g.computeVertexNormals();
  return g;
}
export function vhTray(wmm, hmm, opt = {}) {
  const train = (opt.mode ?? "train") === "train", az = opt.az ?? 14, el = opt.el ?? 36;
  const nS0 = opt.nS ?? 4, qg0 = opt.qg ?? 0, rp0 = opt.rp ?? 5.3;
  const PW1 = (4 + nS0) * 2.25 + (2 + nS0 - 1) * 0.55 + 2 * 1.5 + 3.2, PD1 = 2 * rp0 + qg0 + 2.25 + 3.0;
  const k = opt.fitW ? opt.fitW / (PW1 * Math.cos(az * Math.PI / 180) + PD1 * Math.sin(az * Math.PI / 180)) : (opt.k ?? 1);
  const st = stage(wmm, hmm, Object.assign({ view: hmm, az, el, target: [0, 6.5, 0], key: 1.5, keyDir: [-7, 26, 15], fill: 0.35, hemi: 0.55, envI: 0.6, ground: false, shR: 10, shExt: 40 }, opt));
  const S = st.scene;
  const add = (g, m, x, y, z) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); S.add(o); return o; };
  const nS = opt.nS ?? 4, known = opt.known ?? 1;
  const groups = [1, 3, nS], tw = 2.25 * k, gap = 0.55 * k, ggap = 1.5 * k, rp = rp0 * k, qg = qg0 * k;
  const xs = []; let x = 0;
  groups.forEach((n, gi) => { for (let j = 0; j < n; j++) { xs.push([x, gi]); x += tw + (j < n - 1 ? gap : 0); } x += ggap; });
  const gw = xs[xs.length - 1][0] + tw, xoff = -gw / 2 + tw / 2;
  const nr = opt.nr ?? 3, span = (nr - 1) * rp + qg, PW = gw + 3.2 * k, PD = span + tw + 3.0 * k, LH = 0.72 * k, LG = 0.42 * k, NL = 8;
  const zr = r => -span / 2 + r * rp + (r === nr - 1 ? qg : 0);
  for (let l = 0; l < NL; l++) {
    const top = l === NL - 1;
    add(vhBox(PW, LH, PD, 1.4 * k), top ? vhMAT("#dbe6f4", { roughness: 0.55 }) : (l % 2 ? vhMAT("#f4f5f7") : vhMAT("#e6e9ed", { roughness: 0.58 })), 0, LH / 2 + l * (LH + LG), 0);
    if (!top) add(vhBox(PW - 0.7 * k, LG + 0.02, PD - 0.7 * k, 1.1 * k), vhMAT(opt.layerCol ?? "#1F5EAD", { roughness: 0.45, clearcoat: 0.15 }), 0, LH + LG / 2 + l * (LH + LG), 0);
  }
  const ytop = NL * (LH + LG) - LG, bm = 1.1 * k;
  const ci = opt.col ?? 4, ri = opt.row ?? 0;
  const mStat = vhMAT("#30363d", { roughness: 0.5 }), mEarly = vhMAT("#c6ccd4", { roughness: 0.5 }), mSoh = vhMAT("#8fb6e6", { roughness: 0.48 }), mWhite = vhMAT("#ffffff", { roughness: 0.55 }), mRimT = vhMAT("#b4bbc4", { roughness: 0.5 }), mRimI = vhMAT("#1F5EAD", { roughness: 0.45, emissive: col("#1F5EAD"), emissiveIntensity: 0.25 });
  const fut = [], th = 0.85 * k, hh = 0.3 * k, y0 = ytop + 0.13 * k;
  for (let r = 0; r < nr; r++) xs.forEach(([xx, gi], j) => {
    const future = r === nr - 1 && gi === 2 && (j - 4) >= known;
    if (future) fut.push(xx + xoff);
    if (future) {
      add(vhBox(tw, th, tw, 0.45 * k), mWhite, xx + xoff, y0 + th / 2, zr(r));
      if (train) add(frameGeo(tw + 0.85 * k, 0.5 * k, tw + 0.85 * k, 0.7 * k, 0.38 * k), mRimT, xx + xoff, y0 + 0.25 * k, zr(r));
      return;
    }
    add(vhBox(tw, th, tw, 0.45 * k), [mStat, mEarly, mSoh][gi], xx + xoff, y0 + th / 2, zr(r));
  });
  if (!train && fut.length) {
    const xa = Math.min(...fut) - tw / 2 - 0.8 * k, xb = Math.max(...fut) + tw / 2 + 0.8 * k, pd = tw + 1.6 * k;
    add(vhBox(xb - xa, 0.16 * k, pd, 0.75 * k), vhMAT("#b8cfee", { roughness: 0.6 }), (xa + xb) / 2, ytop + 0.08 * k, zr(nr - 1));
  }
  if (!train && opt.lock) {
    const zc = PD / 2 + 0.62, yc = ytop * 0.42, bw = 5.0, bh = 3.4;
    add(vhBox(bw, bh, 1.2, 0.5), vhMAT("#1F5EAD", { roughness: 0.42, clearcoat: 0.2 }), 0, yc, zc);
    const shm = vhMAT("#aab2bb", { roughness: 0.35 });
    const sh = new THREE.Mesh(new THREE.TorusGeometry(1.45, 0.36, 20, 48, Math.PI), shm); sh.position.set(0, yc + bh / 2 + 0.25, zc); S.add(sh);
    for (const sx of [-1.45, 1.45]) { const g = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.36, 0.5, 24), shm); g.position.set(sx, yc + bh / 2, zc); S.add(g); }
    const kh = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.38, 0.1, 32), vhMAT("#0d2f5c", { roughness: 0.5 })); kh.rotation.x = Math.PI / 2; kh.position.set(0, yc + 0.15, zc + 0.62); S.add(kh);
    const ks = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.8, 0.1), vhMAT("#0d2f5c", { roughness: 0.5 })); ks.position.set(0, yc - 0.4, zc + 0.62); S.add(ks);
  }
  const out = st.done();
  out.colX = xs.map(([xx]) => xx + xoff); out.groups = groups; out.zr = zr; out.ytop = ytop; out.PW = PW; out.PD = PD; out.tw = tw; out.fut = fut; out.col = ci; out.row = ri; out.NL = NL; out.LH = LH; out.LG = LG;
  out.tileBase = y0; out.tileTop = y0 + th; out.slotFloor = y0 + 0.33 * k; out.slotTop = y0 + 0.36 * k; out.xs0 = xs; out.gw = gw; out.bm = bm; out.k = k; out.nr = nr;
  return out;
}

export function lockAsset(wmm, hmm, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: 1.25, az: 22, el: 16, target: [0, 0.45, 0], shadow: 0.12, shR: 6 }, opt));
  const S = st.scene;
  const body = mesh(rbox(0.62, 0.22, 0.5, 0.09), satin("#1F5EAD", { roughness: 0.45 }), 0, 0.27, 0); body.rotation.x = Math.PI / 2; S.add(body);
  const sh = new THREE.Mesh(new THREE.TorusGeometry(0.19, 0.045, 20, 64, Math.PI), satin("#aeb6bf", { roughness: 0.4 }));
  sh.position.set(0, 0.52, 0); S.add(sh);
  for (const sx of [-0.19, 0.19]) S.add(mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.06, 24), satin("#aeb6bf", { roughness: 0.4 }), sx, 0.5, 0));
  const kh = mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.05, 32), matte("#0d2f5c"), 0, 0.29, 0.11); kh.rotation.x = Math.PI / 2; S.add(kh);
  return st.done();
}

export function cellRow(wmm, hmm, colors, opt = {}) {
  const pitch = opt.pitch ?? 1.0, r = opt.r ?? 0.33, h = opt.h ?? 1.45, n = colors.length;
  const st = stage(wmm, hmm, Object.assign({ view: 2.4, az: 0, el: 14, target: [0, 0.78, 0], shadow: 0.12, keyDir: [-3, 18, 9], shR: 8 }, opt));
  const S = st.scene;
  const tops = [];
  colors.forEach((c, i) => {
    const x = (i - (n - 1) / 2) * pitch, f = 0.05;
    const prof = [new THREE.Vector2(0.0001, 0)];
    for (let k = 0; k <= 8; k++) { const a = -Math.PI / 2 + k / 8 * Math.PI / 2; prof.push(new THREE.Vector2(r - f + f * Math.cos(a), f + f * Math.sin(a))); }
    for (let k = 0; k <= 8; k++) { const a = k / 8 * Math.PI / 2; prof.push(new THREE.Vector2(r - f + f * Math.cos(a), h - f + f * Math.sin(a))); }
    prof.push(new THREE.Vector2(0.0001, h));
    const c1 = Array.isArray(c) ? c[0] : c, c2 = Array.isArray(c) ? c[1] : null;
    S.add(mesh(new THREE.LatheGeometry(prof, 96), satin(c1, { roughness: 0.45 }), x, 0, 0));
    if (c2) S.add(mesh(new THREE.CylinderGeometry(r * 1.003, r * 1.003, h * 0.5 - 0.06, 96, 1, true), satin(c2, { roughness: 0.45 }), x, h * 0.75 - 0.03, 0));
    S.add(mesh(new THREE.CylinderGeometry(r * 1.008, r * 1.008, h * 0.2, 96, 1, true), satin("#f4f5f7", { roughness: 0.55 }), x, h * 0.72, 0));
    S.add(mesh(new THREE.CylinderGeometry(r * 0.8, r * 0.8, 0.03, 64), satin("#d4d9df", { roughness: 0.4 }), x, h + 0.005, 0));
    S.add(mesh(new THREE.CylinderGeometry(r * 0.3, r * 0.33, 0.08, 48), satin("#c5cbd2", { roughness: 0.4 }), x, h + 0.05, 0));
    tops.push(x);
  });
  const out = st.done(); out.xs = tops; out.cellH = h; return out;
}

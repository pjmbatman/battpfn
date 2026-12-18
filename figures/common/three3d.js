// Offscreen three.js renderer: 3D relief maps rasterised to PNG and embedded in the SVG (Fig 1).
import * as THREE from "./vendor/three.module.min.js";

const DPI = 600, MM = 25.4;
const px = mm => Math.round(mm / MM * DPI);

function studioEnv(renderer) {
  const s = new THREE.Scene();
  const dome = new THREE.Mesh(new THREE.SphereGeometry(50, 48, 24), new THREE.ShaderMaterial({
    side: THREE.BackSide, uniforms: {},
    vertexShader: "varying vec3 p; void main(){ p = normalize(position); gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }",
    fragmentShader: "varying vec3 p; void main(){ float t = clamp(p.y*0.5+0.5,0.,1.); vec3 c = mix(vec3(0.62,0.64,0.68), vec3(1.0), smoothstep(0.25,0.95,t)); gl_FragColor = vec4(c,1.); }"
  }));
  s.add(dome);
  const box = (w, h, pos, I) => { const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(I, I, I), side: THREE.DoubleSide })); m.position.copy(pos); m.lookAt(0, 0, 0); s.add(m); };
  box(30, 18, new THREE.Vector3(-20, 30, 20), 3.0);
  box(20, 30, new THREE.Vector3(30, 10, -10), 1.6);
  const pm = new THREE.PMREMGenerator(renderer);
  return pm.fromScene(s, 0.02).texture;
}

function stage(wmm, hmm, opt = {}) {
  const W = px(wmm), H = px(hmm);
  const canvas = document.createElement("canvas"); canvas.width = W; canvas.height = H;
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  r.setPixelRatio(1); r.setSize(W, H, false);
  r.outputColorSpace = THREE.SRGBColorSpace; r.toneMapping = THREE.NeutralToneMapping; r.toneMappingExposure = opt.exposure || 1.0;
  r.shadowMap.enabled = true; r.shadowMap.type = THREE.VSMShadowMap;
  r.setClearColor(0xffffff, 0);
  const scene = new THREE.Scene(); scene.environment = studioEnv(r);
  const aspect = W / H, vs = opt.view || 6;
  const cam = new THREE.OrthographicCamera(-vs * aspect / 2, vs * aspect / 2, vs / 2, -vs / 2, 0.1, 200);
  const az = (opt.az ?? 40) * Math.PI / 180, el = (opt.el ?? 28) * Math.PI / 180, R = 60;
  const tgt = opt.target ? new THREE.Vector3(opt.target.x, opt.target.y, opt.target.z) : new THREE.Vector3(0, 0, 0);
  cam.position.set(tgt.x + R * Math.cos(el) * Math.sin(az), tgt.y + R * Math.sin(el), tgt.z + R * Math.cos(el) * Math.cos(az));
  cam.lookAt(tgt); cam.updateMatrixWorld(); cam.updateProjectionMatrix();
  const key = new THREE.DirectionalLight(0xffffff, opt.key ?? 1.6);
  key.position.set(tgt.x - 8, tgt.y + 22, tgt.z + 12); key.target.position.copy(tgt);
  key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 10; key.shadow.blurSamples = 20; key.shadow.bias = -0.0004;
  const sc = key.shadow.camera; sc.left = -vs * 2; sc.right = vs * 2; sc.top = vs * 2; sc.bottom = -vs * 2; sc.near = 1; sc.far = 80;
  scene.add(key, key.target);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb8c0cc, opt.hemi ?? 0.35));
  if (opt.ground !== false) {
    const g = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.ShadowMaterial({ opacity: opt.shadow ?? 0.16 }));
    g.rotation.x = -Math.PI / 2; g.position.y = opt.groundY ?? 0; g.receiveShadow = true; scene.add(g);
  }
  const done = () => {
    r.render(scene, cam);
    const url = canvas.toDataURL("image/png");
    const project = (x, y, z) => { const v = new THREE.Vector3(x, y, z).project(cam); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H]; };
    r.dispose();
    return { url, w: W, h: H, project };
  };
  return { scene, cam, done, THREE };
}

const C = (hex) => new THREE.Color(hex);

function cellMesh(color, opt = {}) {
  const r = opt.r ?? 0.42, h = opt.h ?? 1.55, f = 0.06, g = new THREE.Group();
  const prof = [];
  prof.push(new THREE.Vector2(0.0001, -h / 2));
  for (let i = 0; i <= 8; i++) { const a = -Math.PI / 2 + i / 8 * Math.PI / 2; prof.push(new THREE.Vector2(r - f + f * Math.cos(a), -h / 2 + f + f * Math.sin(a))); }
  for (let i = 0; i <= 8; i++) { const a = i / 8 * Math.PI / 2; prof.push(new THREE.Vector2(r - f + f * Math.cos(a), h / 2 - f + f * Math.sin(a))); }
  prof.push(new THREE.Vector2(0.0001, h / 2));
  const body = new THREE.Mesh(new THREE.LatheGeometry(prof, 96), new THREE.MeshPhysicalMaterial({ color: C(color), roughness: 0.32, metalness: 0.0, clearcoat: 0.9, clearcoatRoughness: 0.12, sheen: 0.2 }));
  body.castShadow = true; body.receiveShadow = true; g.add(body);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(r * 0.9, 0.018, 12, 96), new THREE.MeshPhysicalMaterial({ color: 0xbfc4cb, metalness: 1, roughness: 0.3 }));
  ring.rotation.x = Math.PI / 2; ring.position.y = h / 2 - 0.035; g.add(ring);
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.86, r * 0.86, 0.02, 96), new THREE.MeshPhysicalMaterial({ color: 0xd9dde3, metalness: 1, roughness: 0.22 }));
  cap.position.y = h / 2 + 0.002; g.add(cap);
  const term = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.32, r * 0.36, 0.07, 64), new THREE.MeshPhysicalMaterial({ color: 0xe6e9ee, metalness: 1, roughness: 0.15 }));
  term.position.y = h / 2 + 0.04; term.castShadow = true; g.add(term);
  const band = new THREE.Mesh(new THREE.CylinderGeometry(r * 1.003, r * 1.003, h * 0.12, 96, 1, true), new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.4, transparent: true, opacity: 0.55 }));
  band.position.y = h * 0.18; g.add(band);
  return g;
}

export function cellPopulation(wmm, hmm, groups, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: opt.view || 5.2, el: 30, az: 38, target: new THREE.Vector3(0, 0.6, 0) }, opt));
  for (const gr of groups) {
    const cols = gr.cols || 3;
    for (let i = 0; i < gr.n; i++) {
      const m = cellMesh(gr.color, { h: gr.h || 1.55 }); const cx = i % cols, cz = Math.floor(i / cols);
      m.position.set(gr.x + cx * 0.95, (gr.h || 1.55) / 2, gr.z + cz * 0.95);
      m.rotation.y = i * 0.7; st.scene.add(m);
    }
  }
  return st.done();
}

export function electrodeStack(wmm, hmm, cathodeHex, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: 4.4, el: 26, az: 34, target: new THREE.Vector3(0, 1.0, 0) }, opt));
  const S = st.scene, L = 3.2, D = 2.2;
  const slab = (y, t, mat) => { const m = new THREE.Mesh(new THREE.BoxGeometry(L, t, D), mat); m.position.y = y; m.castShadow = true; m.receiveShadow = true; S.add(m); return m; };
  const cu = new THREE.MeshPhysicalMaterial({ color: 0xc87a4b, metalness: 1, roughness: 0.28 });
  const al = new THREE.MeshPhysicalMaterial({ color: 0xcfd4da, metalness: 1, roughness: 0.25 });
  slab(0.05, 0.06, cu);
  const rng = mulberry(7);
  const flake = new THREE.SphereGeometry(1, 20, 12);
  const nA = 170, an = new THREE.InstancedMesh(flake, new THREE.MeshPhysicalMaterial({ color: 0x3a3f47, roughness: 0.45, metalness: 0.2, clearcoat: 0.4 }), nA);
  const M = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler();
  for (let i = 0; i < nA; i++) {
    e.set((rng() - 0.5) * 0.6, rng() * Math.PI, (rng() - 0.5) * 0.6); q.setFromEuler(e);
    const sx = 0.16 + rng() * 0.08;
    M.compose(new THREE.Vector3((rng() - 0.5) * (L - 0.25), 0.18 + rng() * 0.36, (rng() - 0.5) * (D - 0.25)), q, new THREE.Vector3(sx, 0.05, sx * 0.8));
    an.setMatrixAt(i, M);
  }
  an.castShadow = true; an.receiveShadow = true; S.add(an);
  const sep = new THREE.Mesh(new THREE.BoxGeometry(L, 0.04, D), new THREE.MeshPhysicalMaterial({ color: 0xf2f4f7, roughness: 0.7, transparent: true, opacity: 0.55 }));
  sep.position.y = 0.74; S.add(sep);
  const nC = 230, ca = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 28, 18), new THREE.MeshPhysicalMaterial({ color: C(cathodeHex), roughness: 0.35, metalness: 0.05, clearcoat: 0.6 }), nC);
  for (let i = 0; i < nC; i++) {
    const rr = 0.07 + rng() * 0.07;
    M.compose(new THREE.Vector3((rng() - 0.5) * (L - 0.2), 0.86 + rng() * 0.38, (rng() - 0.5) * (D - 0.2)), new THREE.Quaternion(), new THREE.Vector3(rr, rr, rr));
    ca.setMatrixAt(i, M);
  }
  ca.castShadow = true; ca.receiveShadow = true; S.add(ca);
  const alF = new THREE.Mesh(new THREE.BoxGeometry(L, 0.06, D * 0.42), al); alF.position.set(0, 1.42, -D * 0.29); alF.castShadow = true; S.add(alF);
  return st.done();
}

export function transformerStack(wmm, hmm, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: 5.0, el: 24, az: 36, target: new THREE.Vector3(0, 1.45, 0), exposure: 1.1 }, opt));
  const S = st.scene, n = opt.layers || 8;
  const glass = new THREE.MeshPhysicalMaterial({ color: C(opt.tint || "#d6ebf8"), roughness: 0.08, metalness: 0, transmission: 0.9, thickness: 0.5, ior: 1.5, clearcoat: 1, clearcoatRoughness: 0.04, attenuationColor: C("#4aa3df"), attenuationDistance: 1.4 });
  const core = new THREE.MeshPhysicalMaterial({ color: C(opt.core || "#0b5d99"), roughness: 0.3, clearcoat: 0.8 });
  for (let i = 0; i < n; i++) {
    const m = new THREE.Mesh(roundedBox(2.4, 0.2, 1.5, 0.08), glass); m.position.y = 0.3 + i * 0.34; m.castShadow = true; S.add(m);
    const c = new THREE.Mesh(roundedBox(2.0, 0.05, 1.15, 0.04), core); c.position.y = 0.3 + i * 0.34; S.add(c);
  }
  const tok = (z, col, k) => {
    const mat = new THREE.MeshPhysicalMaterial({ color: C(col), roughness: 0.3, clearcoat: 0.8 });
    for (let j = 0; j < k; j++) { const c = new THREE.Mesh(roundedBox(0.17, 0.17, 0.17, 0.04), mat); c.position.set(-1.05 + j * 0.25, 0.09, z); c.castShadow = true; S.add(c); }
  };
  if (opt.tokens !== false) { [1.05, 1.3, 1.55].forEach(z => tok(z, "#a6abb3", 9)); tok(1.85, opt.qcol || "#0072B2", 9); }
  return st.done();
}

export function modelCopies(wmm, hmm, tags, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: 4.6, el: 26, az: 36, target: new THREE.Vector3(0.9, 0.7, 0) }, opt));
  const S = st.scene, mat = new THREE.MeshPhysicalMaterial({ color: 0xc9ccd2, roughness: 0.4, clearcoat: 0.6 });
  tags.forEach((col, i) => {
    const g = new THREE.Group();
    for (let k = 0; k < 4; k++) { const m = new THREE.Mesh(roundedBox(1.3, 0.16, 0.9, 0.05), mat); m.position.y = 0.12 + k * 0.22; m.castShadow = true; g.add(m); }
    const t = new THREE.Mesh(roundedBox(1.3, 0.05, 0.9, 0.02), new THREE.MeshPhysicalMaterial({ color: C(col), roughness: 0.3, clearcoat: 0.8 }));
    t.position.y = 0.12 + 4 * 0.22 - 0.02; t.castShadow = true; g.add(t);
    g.position.set(i * 0.95, 0, -i * 0.85); S.add(g);
  });
  return st.done();
}

export function densityTerrain(wmm, hmm, tiles, opt = {}) {
  const TW = 1.3, TD = 1.6, HZ = opt.hz || 0.75, gap = 0.25;
  const st = stage(wmm, hmm, Object.assign({ view: opt.view || 3.1, el: 32, az: 22, target: new THREE.Vector3((tiles.length - 1) * (TW + gap) / 2, 0.25, 0), ground: true, shadow: 0.1 }, opt));
  const S = st.scene;
  const meta = [];
  tiles.forEach((t, i) => {
    const nx = t.grid.length, ny = t.grid[0].length, x0 = i * (TW + gap);
    let G = t.grid.map(r => r.slice());
    for (let it = 0; it < 2; it++) {
      G = G.map((r, a) => r.map((v, b) => (G[Math.max(0, a - 1)][b] + 2 * v + G[Math.min(nx - 1, a + 1)][b]) / 4));
      G = G.map((r, a) => r.map((v, b) => (r[Math.max(0, b - 1)] + 2 * v + r[Math.min(ny - 1, b + 1)]) / 4));
    }
    const nz = G.flat().filter(v => v > 0).sort((p, q) => p - q); const mx = nz.length ? nz[Math.floor(0.97 * (nz.length - 1))] : 1;
    G = G.map(r => r.map(v => Math.min(v, mx)));
    const geo = new THREE.PlaneGeometry(TW, TD, nx - 1, ny - 1); geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position, cols = new Float32Array(pos.count * 3), base = C(t.color), white = new THREE.Color(0xf4f6f9);
    for (let k = 0; k < pos.count; k++) {
      const a = Math.round((pos.getX(k) / TW + 0.5) * (nx - 1)), b = Math.round((-pos.getZ(k) / TD + 0.5) * (ny - 1));
      const v = Math.pow(G[a][b] / mx, 0.55); pos.setY(k, v * HZ);
      const c = white.clone().lerp(base, Math.min(1, 0.06 + 1.1 * Math.sqrt(v))); cols.set([c.r, c.g, c.b], 3 * k);
    }
    geo.setAttribute("color", new THREE.BufferAttribute(cols, 3)); geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.55, clearcoat: 0.25, side: THREE.DoubleSide }));
    mesh.position.x = x0; mesh.castShadow = true; mesh.receiveShadow = true; S.add(mesh);
    const slab = new THREE.Mesh(new THREE.BoxGeometry(TW, 0.04, TD), new THREE.MeshPhysicalMaterial({ color: 0xeef0f3, roughness: 0.7 }));
    slab.position.set(x0, -0.02, 0); slab.receiveShadow = true; S.add(slab);
    const hAt = (u, v) => { const a = Math.min(nx - 1, Math.max(0, Math.round(u * (nx - 1)))), b = Math.min(ny - 1, Math.max(0, Math.round(v * (ny - 1)))); return Math.pow(G[a][b] / mx, 0.55) * HZ; };
    const lm = new THREE.LineBasicMaterial({ color: 0x1d1f24, transparent: true, opacity: opt.lineOpacity ?? 0.5 });
    for (const ln of t.lines || []) {
      const pts = ln.filter(([u, v]) => u >= 0 && u <= 1 && v >= 0 && v <= 1).map(([u, v]) => new THREE.Vector3(x0 + (u - 0.5) * TW, hAt(u, v) + 0.012, (0.5 - v) * TD));
      if (pts.length > 1) S.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lm));
    }
    meta.push({ x0, TW, TD });
  });
  const out = st.done(); out.meta = meta; out.HZ = HZ; return out;
}

function roundedBox(w, h, d, r) {
  const s = new THREE.Shape(), x = -w / 2 + r, y = -d / 2 + r, W = w - 2 * r, D = d - 2 * r;
  s.moveTo(x, y - r); s.lineTo(x + W, y - r); s.quadraticCurveTo(x + W + r, y - r, x + W + r, y); s.lineTo(x + W + r, y + D);
  s.quadraticCurveTo(x + W + r, y + D + r, x + W, y + D + r); s.lineTo(x, y + D + r); s.quadraticCurveTo(x - r, y + D + r, x - r, y + D); s.lineTo(x - r, y);
  s.quadraticCurveTo(x - r, y - r, x, y - r);
  const bev = Math.min(r * 0.6, h * 0.45);
  const g = new THREE.ExtrudeGeometry(s, { depth: h - 2 * bev, bevelEnabled: true, bevelThickness: bev, bevelSize: bev * 0.8, bevelSegments: 4, curveSegments: 8 });
  g.rotateX(-Math.PI / 2); g.translate(0, -(h - 2 * bev) / 2, 0); g.computeVertexNormals();
  return g;
}
function mulberry(a) { return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

export function reliefMap(wmm, hmm, grid, color, opt = {}) {
  const W = px(wmm), H = px(hmm), TW = 1, TD = hmm / wmm;
  const canvas = document.createElement("canvas"); canvas.width = W; canvas.height = H;
  const r = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  r.setPixelRatio(1); r.setSize(W, H, false); r.outputColorSpace = THREE.SRGBColorSpace; r.toneMapping = THREE.NeutralToneMapping;
  r.shadowMap.enabled = true; r.shadowMap.type = THREE.VSMShadowMap; r.setClearColor(0xffffff, 0);
  const scene = new THREE.Scene(); scene.environment = studioEnv(r);
  const cam = new THREE.OrthographicCamera(-TW / 2, TW / 2, TD / 2, -TD / 2, 0.1, 50);
  cam.position.set(0, 20, 0); cam.up.set(0, 0, -1); cam.lookAt(0, 0, 0); cam.updateProjectionMatrix();
  const key = new THREE.DirectionalLight(0xffffff, 1.5); key.position.set(-6, 9, -5); key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048); key.shadow.radius = 6; key.shadow.blurSamples = 16; key.shadow.bias = -0.0005;
  Object.assign(key.shadow.camera, { left: -1, right: 1, top: 1, bottom: -1, near: 0.1, far: 40 }); scene.add(key);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xdfe4ea, 0.55));
  const nx = grid.length, ny = grid[0].length;
  let G = grid.map(q => q.slice());
  for (let it = 0; it < 3; it++) {
    G = G.map((q, a) => q.map((v, b) => (G[Math.max(0, a - 1)][b] + 2 * v + G[Math.min(nx - 1, a + 1)][b]) / 4));
    G = G.map((q, a) => q.map((v, b) => (q[Math.max(0, b - 1)] + 2 * v + q[Math.min(ny - 1, b + 1)]) / 4));
  }
  const nz = G.flat().filter(v => v > 0).sort((p, q) => p - q), mx = nz.length ? nz[Math.floor(0.9 * (nz.length - 1))] : 1;
  const SEG_X = 160, SEG_Y = Math.round(160 * TD);
  const geo = new THREE.PlaneGeometry(TW, TD, SEG_X, SEG_Y); geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position, cols = new Float32Array(pos.count * 3), base = new THREE.Color(color), white = new THREE.Color(0xf7f8fa);
  const bil = (u, v) => { const x = u * (nx - 1), y = v * (ny - 1), a = Math.floor(x), b = Math.floor(y), fa = x - a, fb = y - b, a1 = Math.min(nx - 1, a + 1), b1 = Math.min(ny - 1, b + 1);
    return (G[a][b] * (1 - fa) + G[a1][b] * fa) * (1 - fb) + (G[a][b1] * (1 - fa) + G[a1][b1] * fa) * fb; };
  const HZ = opt.hz ?? 0.11;
  for (let k = 0; k < pos.count; k++) {
    const u = pos.getX(k) / TW + 0.5, v = 0.5 - pos.getZ(k) / TD;
    const d = Math.min(1, bil(Math.min(1, Math.max(0, u)), Math.min(1, Math.max(0, v))) / mx), h = Math.log1p(40 * d) / Math.log1p(40);
    pos.setY(k, h * HZ);
    const c = white.clone().lerp(base, Math.min(0.92, 0.02 + 0.95 * h)); cols.set([c.r, c.g, c.b], 3 * k);
  }
  geo.setAttribute("color", new THREE.BufferAttribute(cols, 3)); geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.5, clearcoat: 0.3, clearcoatRoughness: 0.4 }));
  mesh.castShadow = true; mesh.receiveShadow = true; scene.add(mesh);
  r.render(scene, cam); const url = canvas.toDataURL("image/png"); r.dispose();
  return { url, w: W, h: H };
}

export function taskCards(wmm, hmm, cards, opt = {}) {
  const CW = opt.cw ?? 1.9, CH = opt.ch ?? 1.3, T = 0.035, dx = opt.dx ?? 0.3, dz = opt.dz ?? 0.42, n = cards.length;
  const st = stage(wmm, hmm, Object.assign({ view: 2.2 + 0.25 * (n - 1), el: 20, az: 24, target: new THREE.Vector3((n - 1) * dx / 2, CH / 2 + 0.04 * (n - 1), -(n - 1) * dz / 2), ground: false }, opt));
  const S = st.scene;
  const glass = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.22, transmission: 0.55, thickness: 0.06, ior: 1.45, clearcoat: 1, clearcoatRoughness: 0.08 });
  const face = new THREE.MeshPhysicalMaterial({ color: 0xf3f6f9, roughness: 0.5, transparent: true, opacity: 0.88 });
  const edge = new THREE.LineBasicMaterial({ color: 0xc3c8d0 });
  const axis = new THREE.MeshBasicMaterial({ color: 0xa3a6ac });
  const PX0 = -CW / 2 + 0.2, PX1 = CW / 2 - 0.14, PY0 = 0.16, PY1 = CH - 0.14;
  const tube = (pts, r, mat) => { if (pts.length < 2) return null; const cv = new THREE.CatmullRomCurve3(pts, false, "centripetal"); const m = new THREE.Mesh(new THREE.TubeGeometry(cv, Math.max(16, pts.length * 3), r, 10, false), mat); m.castShadow = true; return m; };
  const meta = [];
  [...cards.keys()].reverse().forEach(i => {
    const cd = cards[i], g = new THREE.Group();
    const body = new THREE.Mesh(roundedBox(CW, T, CH, 0.07), glass); body.rotation.x = Math.PI / 2; body.position.y = CH / 2; body.castShadow = true; body.receiveShadow = true; g.add(body);
    const pane = new THREE.Mesh(new THREE.PlaneGeometry(CW - 0.08, CH - 0.08), face); pane.position.set(0, CH / 2, T / 2 + 0.002); g.add(pane);
    const eg = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(CW - 0.02, CH - 0.02)), edge); eg.position.copy(pane.position); eg.position.z += 0.001; g.add(eg);
    const z = T / 2 + 0.012, P = (u, v) => new THREE.Vector3(PX0 + u * (PX1 - PX0), PY0 + v * (PY1 - PY0), z);
    g.add(tube([P(0, 1.02), P(0, 0)], 0.006, axis)); g.add(tube([P(0, 0), P(1.02, 0)], 0.006, axis));
    if (cd.vline != null) { const vl = tube([P(cd.vline, 0), P(cd.vline, 1.0)], 0.005, axis); if (vl) g.add(vl); }
    for (const c of cd.curves) {
      const mat = new THREE.MeshPhysicalMaterial({ color: C(c.color), roughness: 0.3, clearcoat: 0.7, transparent: c.opacity != null, opacity: c.opacity ?? 1 });
      const m = tube(c.pts.map(([u, v]) => P(u, v)), c.r ?? 0.022, mat); if (m) g.add(m);
    }
    g.position.set(i * dx, 0, -i * dz); S.add(g);
    meta[i] = { P: (u, v) => P(u, v).add(g.position) };
  });
  const out = st.done(); out.cardAt = (i, u, v) => { const p = meta[i].P(u, v); return out.project(p.x, p.y, p.z); }; return out;
}

export function cutawayCell(wmm, hmm, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: 3.4, el: 24, az: 40, target: new THREE.Vector3(0, 1.15, 0), shadow: 0.12 }, opt));
  const S = st.scene, Hc = 2.3, a0 = 0, a1 = 1.5 * Math.PI;
  const sector = (r0, r1, h, mat, y = 0) => {
    const sh = new THREE.Shape(); sh.absarc(0, 0, r1, a0, a1, false); sh.lineTo(r0 * Math.cos(a1), r0 * Math.sin(a1)); sh.absarc(0, 0, r0, a1, a0, true); sh.closePath();
    const g = new THREE.ExtrudeGeometry(sh, { depth: h, bevelEnabled: false, curveSegments: 96 }); g.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(g, mat); m.position.y = y; m.castShadow = true; m.receiveShadow = true; S.add(m); return m;
  };
  const M = (c, o = {}) => new THREE.MeshPhysicalMaterial(Object.assign({ color: C(c), roughness: 0.4, clearcoat: 0.3 }, o));
  const mats = [M("#c87a4b", { metalness: 0.8, roughness: 0.3 }), M("#3b4048"), M("#eef1f4", { roughness: 0.8 }), M(opt.cathode || "#2F6DB5"), M("#cfd4da", { metalness: 0.8, roughness: 0.3 }), M("#eef1f4", { roughness: 0.8 })];
  let r = 0.2, i = 0; const t = 0.052;
  while (r + t < 0.93) { sector(r, r + t * 0.92, Hc, mats[i % mats.length]); r += t; i++; }
  sector(0.95, 1.0, Hc + 0.04, M("#b9bfc7", { metalness: 0.9, roughness: 0.22, clearcoat: 0.8 }), -0.02);
  const core = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.17, Hc + 0.1, 48), M("#9aa1a8", { metalness: 0.6 })); core.position.y = Hc / 2; S.add(core);
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.32, 0.1, 48), M("#d9dde3", { metalness: 1, roughness: 0.2 })); cap.position.y = Hc + 0.06; cap.castShadow = true; S.add(cap);
  const out = st.done(); out.R = 1.0; out.H = Hc; return out;
}

export function taskCurtain(wmm, hmm, cells, levels, opt = {}) {
  const LX = opt.lx ?? 3.2, HY = opt.hy ?? 1.5, dz = opt.dz ?? 0.42, n = cells.length;
  const st = stage(wmm, hmm, Object.assign({ view: 3.1, el: 22, az: 32, target: new THREE.Vector3(0, HY * 0.45, -(n - 1) * dz / 2), shadow: 0.1 }, opt));
  const S = st.scene, X = u => -LX / 2 + u * LX, Y = v => 0.04 + v * HY, Z = i => -i * dz + 0.0;
  const floor = new THREE.Mesh(roundedBox(LX + 0.35, 0.05, n * dz + 0.35, 0.06), new THREE.MeshPhysicalMaterial({ color: 0xeef1f4, roughness: 0.6, clearcoat: 0.3 }));
  floor.position.set(0, -0.0, -(n - 1) * dz / 2); floor.receiveShadow = true; S.add(floor);
  const back = new THREE.Mesh(new THREE.PlaneGeometry(LX + 0.35, HY + 0.15), new THREE.MeshPhysicalMaterial({ color: 0xf4f6f8, roughness: 0.7, transparent: true, opacity: 0.85, side: THREE.DoubleSide }));
  back.position.set(0, (HY + 0.15) / 2, -(n - 1) * dz - 0.2); back.receiveShadow = true; S.add(back);
  const gl = new THREE.LineBasicMaterial({ color: 0xc9ced5 });
  for (const v of opt.grid || []) S.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(-LX / 2 - 0.15, Y(v), -(n - 1) * dz - 0.19), new THREE.Vector3(LX / 2 + 0.15, Y(v), -(n - 1) * dz - 0.19)]), gl));
  cells.forEach((c, i) => {
    const pts = c.pts.map(([u, v]) => new THREE.Vector3(X(u), Y(v), Z(i)));
    if (pts.length < 2) return;
    const tube = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts, false, "centripetal"), pts.length * 3, i ? 0.022 : 0.03, 10, false), new THREE.MeshPhysicalMaterial({ color: C(c.color), roughness: 0.3, clearcoat: 0.8 }));
    tube.castShadow = true; S.add(tube);
  });
  const sp = new THREE.SphereGeometry(1, 20, 14), sm = new THREE.MeshPhysicalMaterial({ color: C(opt.levelColor || "#1F5EAD"), roughness: 0.25, clearcoat: 1 });
  const lm = new THREE.LineDashedMaterial({ color: 0x8d949b, dashSize: 0.04, gapSize: 0.035 });
  for (const L of levels) {
    const m = new THREE.Mesh(sp, sm); m.scale.setScalar(0.045); m.position.set(X(L.u), Y(L.v), Z(0)); m.castShadow = true; S.add(m);
    if (L.drop) { const ln = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(X(L.u), Y(L.v), Z(0)), new THREE.Vector3(X(L.u), 0.03, Z(0))]), lm); ln.computeLineDistances(); S.add(ln); }
  }
  const out = st.done(); out.X = X; out.Y = Y; out.Z = Z; return out;
}

export function tokenStack(wmm, hmm, cols, rows, opt = {}) {
  const st = stage(wmm, hmm, Object.assign({ view: 5.4, el: 26, az: -32, target: new THREE.Vector3(0, 1.35, 0), shadow: 0.08 }, opt));
  const S = st.scene, R = rows.length, dzr = 0.42, Z = r => (R - 1) * dzr / 2 - r * dzr, PL = opt.layersY || [0, 1.05, 1.55, 2.6];
  const xmin = Math.min(...cols.map(c => c.x)) - 0.32, xmax = Math.max(...cols.map(c => c.x)) + 0.32, PW = xmax - xmin, PD = R * dzr + 0.3, xc = (xmin + xmax) / 2;
  const plane = (y, op) => { const m = new THREE.Mesh(roundedBox(PW, 0.035, PD, 0.07), new THREE.MeshPhysicalMaterial({ color: 0xe9edf2, roughness: 0.5, transparent: op < 1, opacity: op, clearcoat: 0.4, depthWrite: op >= 1 })); m.position.set(xc, y, 0); m.receiveShadow = true; S.add(m); return m; };
  PL.forEach((y, i) => plane(y, i === 0 ? 1 : 0.55));
  const cube = (x, y, z, s, mat) => { const m = new THREE.Mesh(roundedBox(s, s, s, s * 0.22), mat); m.position.set(x, y + s / 2 + 0.018, z); m.castShadow = true; S.add(m); return m; };
  const mat = c => new THREE.MeshPhysicalMaterial({ color: C(c), roughness: 0.32, clearcoat: 0.8 });
  const COL = Object.assign({ static: "#5b6168", snap: "#8d949b", level: "#9fb4cc", qlevel: "#1F5EAD", now: "#E0662F", unknown: "#ffffff" }, opt.colors || {});
  const unk = new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.15, transmission: 0.6, thickness: 0.2, transparent: true, opacity: 0.75, clearcoat: 1 });
  const cens = new THREE.MeshPhysicalMaterial({ color: C("#dfe3e8"), roughness: 0.6 });
  const pos = {};
  rows.forEach((rw, r) => cols.forEach((c, j) => {
    if (c.kind === "now" && rw.role !== "query") return;
    let m;
    if (rw.role === "query" && c.kind === "level" && !rw.known[j]) m = unk;
    else if (rw.censored && rw.censored[j]) m = cens;
    else m = mat(c.kind === "level" ? (rw.role === "query" ? COL.qlevel : COL.level) : COL[c.kind]);
    cube(c.x, PL[0], Z(r), 0.2, m); pos[`${r},${j}`] = [c.x, PL[0] + 0.12, Z(r)];
  }));
  const dot = new THREE.SphereGeometry(1, 14, 10), dmat = new THREE.MeshPhysicalMaterial({ color: C("#7f93ab"), roughness: 0.3, clearcoat: 0.8 });
  for (let li = 1; li < PL.length - 1; li++) rows.forEach((rw, r) => cols.forEach((c, j) => { if (c.kind === "now" && rw.role !== "query") return; const m = new THREE.Mesh(dot, dmat); m.scale.setScalar(0.055); m.position.set(c.x, PL[li] + 0.075, Z(r)); S.add(m); }));
  const AL = PL[opt.arcLayer ?? 2] + 0.075, f = opt.focus, fx = cols[f].x;
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.014, 10, 40), new THREE.MeshPhysicalMaterial({ color: C("#1F5EAD"), roughness: 0.3 })); ring.rotation.x = Math.PI / 2; ring.position.set(fx, AL, Z(0)); S.add(ring);
  const fm = new THREE.Mesh(dot, new THREE.MeshPhysicalMaterial({ color: C("#1F5EAD"), roughness: 0.25, clearcoat: 1 })); fm.scale.setScalar(0.075); fm.position.set(fx, AL, Z(0)); S.add(fm);
  const arc = (x1, z1, x2, z2, h, col, rad) => { const c = new THREE.QuadraticBezierCurve3(new THREE.Vector3(x1, AL, z1), new THREE.Vector3((x1 + x2) / 2, AL + h, (z1 + z2) / 2), new THREE.Vector3(x2, AL, z2)); const m = new THREE.Mesh(new THREE.TubeGeometry(c, 40, rad, 8, false), new THREE.MeshPhysicalMaterial({ color: C(col), roughness: 0.3, clearcoat: 0.6 })); S.add(m); };
  for (const j of opt.within || []) arc(fx, Z(0), cols[j].x, Z(0), 0.08 + 0.06 * Math.abs(cols[j].x - fx), opt.withinColor || "#1F5EAD", 0.012);
  for (let r = 1; r < R; r++) arc(fx, Z(0), fx, Z(r), 0.22 + 0.1 * r, opt.acrossColor || "#EB6933", 0.014);
  const dm = new THREE.LineDashedMaterial({ color: 0x8d949b, dashSize: 0.05, gapSize: 0.04 });
  const vline = (x, z, y0, y1) => { const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(x, y0, z), new THREE.Vector3(x, y1, z)]), dm); l.computeLineDistances(); S.add(l); };
  vline(fx, Z(0), PL[0] + 0.24, PL[PL.length - 1]);
  const top = PL[PL.length - 1] + 0.02, bmat = new THREE.MeshPhysicalMaterial({ color: C("#1F5EAD"), roughness: 0.35, clearcoat: 0.6 }), bmatL = new THREE.MeshPhysicalMaterial({ color: C("#A8C7EB"), roughness: 0.4, clearcoat: 0.4 });
  for (const hst of opt.hists || []) {
    const x = cols[hst.col].x, nb = hst.bins.length, bw = (PD - 0.3) / nb, mx = Math.max(...hst.bins);
    hst.bins.forEach((b, k) => { const h = 0.02 + 0.55 * b / mx; const m = new THREE.Mesh(new THREE.BoxGeometry(0.16, h, bw * 0.82), hst.inner && hst.inner[k] ? bmat : bmatL); m.position.set(x, top + h / 2, PD / 2 - 0.15 - (k + 0.5) * bw); m.castShadow = true; S.add(m); });
  }
  const out = st.done(); out.Z = Z; out.PL = PL; out.pos = pos; out.PD = PD; out.xmin = xmin; out.xmax = xmax; return out;
}

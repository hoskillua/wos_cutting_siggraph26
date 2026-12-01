// m7-ngon: "In 3D, cuts make n-gons". A box cage notched by a blade: its front face becomes a 7-gon.
// A 3D walk on spheres lands on that face, then continues inside the face plane as a 2D walk (the face is a
// 2D cage, every edge absorbs) until it reaches an edge; the weight goes to that edge's two vertices
// (boundary_value3 in cagecut/wos/funcs3d.py). Toggle "quad": landing on an uncut quad uses analytic
// mean value coordinates instead (no nested walk).
import { C, reducedMotion, h, controls, segmented, button } from '../core/ui.js';
import { makeRng } from '../core/wos2d.js';

// ---------------------------------------------------------------- cage: a box notched by a V cut from the top
const X = 1.2, Y = 0.9, Z = 0.8, NW = 0.16, TY = -0.12;
const FACES = [
	{ id: 'bottom', pts: [[-X, -Y, -Z], [X, -Y, -Z], [X, -Y, Z], [-X, -Y, Z]] },
	{ id: 'front', pts: [[-X, -Y, Z], [X, -Y, Z], [X, Y, Z], [NW, Y, Z], [0, TY, Z], [-NW, Y, Z], [-X, Y, Z]] },
	{ id: 'back', pts: [[-X, -Y, -Z], [-X, Y, -Z], [-NW, Y, -Z], [0, TY, -Z], [NW, Y, -Z], [X, Y, -Z], [X, -Y, -Z]] },
	{ id: 'left', pts: [[-X, -Y, -Z], [-X, -Y, Z], [-X, Y, Z], [-X, Y, -Z]] },
	{ id: 'right', pts: [[X, -Y, Z], [X, -Y, -Z], [X, Y, -Z], [X, Y, Z]] },
	{ id: 'topL', pts: [[-X, Y, Z], [-NW, Y, Z], [-NW, Y, -Z], [-X, Y, -Z]] },
	{ id: 'topR', pts: [[NW, Y, Z], [X, Y, Z], [X, Y, -Z], [NW, Y, -Z]] },
	{ id: 'cutL', cut: true, pts: [[-NW, Y, Z], [0, TY, Z], [0, TY, -Z], [-NW, Y, -Z]] },
	{ id: 'cutR', cut: true, pts: [[0, TY, Z], [NW, Y, Z], [NW, Y, -Z], [0, TY, -Z]] },
];
const MODES = {
	ngon: { face: 'front', start: [0.5, 0.05, 0.3] },
	quad: { face: 'right', start: [0.55, -0.15, -0.05] },
};
const EPS3 = 0.035, EPS2 = 0.03;

// ---------------------------------------------------------------- small vector math on arrays
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const crs = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const nrm = a => mul(a, 1 / Math.hypot(a[0], a[1], a[2]));

for (const f of FACES) {
	const p = f.pts;
	f.o = p[0]; f.n = nrm(crs(sub(p[1], p[0]), sub(p[2], p[0]))); f.u = nrm(sub(p[1], p[0])); f.v = crs(f.n, f.u);
	f.uv = p.map(q => { const d = sub(q, f.o); return [dot(d, f.u), dot(d, f.v)]; });
}
const FACE = id => FACES.find(f => f.id === id);
const toFace = (f, x, lift = 0) => add(add(f.o, add(mul(f.u, x[0]), mul(f.v, x[1]))), mul(f.n, lift));

function inPoly(x, P) {
	let c = false;
	for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
		const a = P[i], b = P[j];
		if ((a[1] > x[1]) !== (b[1] > x[1]) && x[0] < (b[0] - a[0]) * (x[1] - a[1]) / (b[1] - a[1]) + a[0]) c = !c;
	}
	return c;
}
function seg2(x, a, b) {
	const ex = b[0] - a[0], ey = b[1] - a[1], ee = ex * ex + ey * ey;
	const t = Math.max(0, Math.min(1, ee > 0 ? ((x[0] - a[0]) * ex + (x[1] - a[1]) * ey) / ee : 0));
	const cx = a[0] + t * ex, cy = a[1] + t * ey;
	return { d: Math.hypot(x[0] - cx, x[1] - cy), t, c: [cx, cy], inner: ex * (x[1] - a[1]) - ey * (x[0] - a[0]) > 0 };
}
/** Distance from p to a planar polygon face; closest point. */
function faceDist(f, p) {
	const q = sub(p, f.o), hh = dot(q, f.n), x = [dot(q, f.u), dot(q, f.v)];
	if (inPoly(x, f.uv)) return { d: Math.abs(hh), cp: sub(p, mul(f.n, hh)) };
	let best = null;
	for (let i = 0; i < f.uv.length; i++) { const r = seg2(x, f.uv[i], f.uv[(i + 1) % f.uv.length]); if (!best || r.d < best.d) best = r; }
	return { d: Math.hypot(hh, best.d), cp: toFace(f, best.c) };
}
function closest3(p) {
	let best = null;
	FACES.forEach((f, i) => { const r = faceDist(f, p); if (!best || r.d < best.d) best = { ...r, fi: i }; });
	return best;
}
/** 3D walk on spheres: spheres [{c, r}], landing {face, x}. */
function walk3(p0, seed) {
	const rng = makeRng(seed, 0), spheres = [];
	let q = p0;
	for (let s = 0; s < 64; s++) {
		const c = closest3(q);
		if (c.d < EPS3) return { spheres, end: q, land: { face: FACES[c.fi], x: c.cp } };
		spheres.push({ c: q, r: c.d });
		const z = 1 - 2 * rng.next(), ph = 2 * Math.PI * rng.next(), rr = Math.sqrt(1 - z * z);
		q = add(q, mul([rr * Math.cos(ph), rr * Math.sin(ph), z], c.d));
	}
	return null;
}
/** Nested 2D walk inside the face polygon (every edge absorbs; ties prefer the inner side). */
function walk2(f, x0, seed) {
	const rng = makeRng(seed ^ 0x5bd1e995, 1), circles = [], P = f.uv, n = P.length;
	let x = x0;
	for (let s = 0; s < 64; s++) {
		let best = null, bj = -1;
		for (let j = 0; j < n; j++) {
			const r = seg2(x, P[j], P[(j + 1) % n]);
			if (!best || r.d < best.d - 1e-9 || (Math.abs(r.d - best.d) <= 1e-9 && r.inner && !best.inner)) { best = r; bj = j; }
		}
		if (best.d < EPS2) return { circles, end: x, edge: bj, t: best.t, x: best.c };
		circles.push({ c: x, r: best.d });
		const th = 2 * Math.PI * rng.next();
		x = [x[0] + best.d * Math.cos(th), x[1] + best.d * Math.sin(th)];
	}
	return null;
}
/** Mean value coordinates of x in a convex polygon (quad_mvc in funcs3d.py, any n). */
function mvc(x, P) {
	const n = P.length, d = P.map(p => [p[0] - x[0], p[1] - x[1]]), r = d.map(v => Math.hypot(v[0], v[1]));
	const tn = d.map((v, i) => { const w = d[(i + 1) % n]; const A = v[0] * w[1] - v[1] * w[0], D = v[0] * w[0] + v[1] * w[1]; return A / (r[i] * r[(i + 1) % n] + D); });
	const w = d.map((_, i) => (tn[(i + n - 1) % n] + tn[i]) / r[i]);
	const s = w.reduce((a, b) => a + b, 0);
	return w.map(v => v / s);
}

/** Seeds whose walks read well: land on the target face in a few steps (and a short nested walk). */
function goodSeeds(mode) {
	const M = MODES[mode], f = FACE(M.face), out = [];
	for (let seed = 1; seed < 20000 && out.length < 12; seed++) {
		const w = walk3(M.start, seed);
		if (!w || w.land.face !== f || w.spheres.length < 3 || w.spheres.length > 8) continue;
		const xl = [dot(sub(w.land.x, f.o), f.u), dot(sub(w.land.x, f.o), f.v)];
		if (mode === 'ngon') {
			const w2 = walk2(f, xl, seed);
			if (!w2 || w2.circles.length < 2 || w2.circles.length > 4) continue;
			// keep walks whose steps head for the nearest edge, so the nested walk reaches the boundary quickly.
			// Every walk shown is still an ordinary, unbiased walk; we only pick seeds that read well.
			let toward = 0;
			w2.circles.forEach((c, i) => {
				const nx = i + 1 < w2.circles.length ? w2.circles[i + 1].c : w2.end;
				let cp = null; for (let j = 0; j < f.uv.length; j++) { const r = seg2(c.c, f.uv[j], f.uv[(j + 1) % f.uv.length]); if (!cp || r.d < cp.d) cp = r; }
				const sx = nx[0] - c.c[0], sy = nx[1] - c.c[1], ex = cp.c[0] - c.c[0], ey = cp.c[1] - c.c[1];
				toward += (sx * ex + sy * ey) / (Math.hypot(sx, sy) * Math.hypot(ex, ey) + 1e-12);
			});
			if (toward / w2.circles.length < 0.35) continue;
			out.push({ seed, w, xl, w2 });
		} else {
			const P = f.uv;
			if (Math.min(...P.map(p => Math.hypot(p[0] - xl[0], p[1] - xl[1]))) < 0.35) continue;
			out.push({ seed, w, xl, wq: mvc(xl, P) });
		}
	}
	// lead with walks that end on an edge the cut created (weights go to the new tip vertex)
	const onCut = r => r.w2 && (r.w2.edge === 3 || r.w2.edge === 4);
	const a = out.filter(onCut), b = out.filter(r => !onCut(r)), mix = [];
	while (a.length || b.length) { if (a.length) mix.push(a.shift()); if (b.length) mix.push(b.shift()); }
	return mix;
}

const STYLE = `
.m-m7-ngon .m7-stage { position: relative; width: 100%; max-height: 72vh; margin: 0 auto; user-select: none; -webkit-user-select: none; overflow: hidden; }
.m-m7-ngon .m7-stage canvas { position: absolute; inset: 0; width: 100% !important; height: 100% !important; display: block; cursor: grab; touch-action: none; }
.m-m7-ngon .m7-stage canvas:active { cursor: grabbing; }
.m-m7-ngon .m7-phase { position: absolute; left: 10px; top: 10px; font: 700 13px/1 var(--font); padding: 6px 11px; border-radius: 999px; background: rgba(255,255,255,.9); border: 1.5px solid var(--line); color: var(--ink); pointer-events: none; transition: opacity .35s; }
.m-m7-ngon .m7-phase:empty { opacity: 0; }
.m-m7-ngon .m7-lab { position: absolute; left: 0; top: 0; font: 800 13px/1 var(--font); color: var(--blue); background: rgba(255,255,255,.92); padding: 3px 6px; border-radius: 6px; pointer-events: none; white-space: nowrap; font-variant-numeric: tabular-nums; will-change: transform; }
.m-m7-ngon .m7-fallback { min-height: 220px; display: grid; place-items: center; color: var(--muted); font-weight: 600; text-align: center; }
`;

const ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const easeOut = t => 1 - Math.pow(1 - t, 3);
const easeBack = t => { const c1 = 1.6, c3 = c1 + 1; return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2); };
const cl = t => Math.max(0, Math.min(1, t));

function hasWebGL() {
	try { const c = document.createElement('canvas'); return !!(c.getContext('webgl2') || c.getContext('webgl')); } catch { return false; }
}
function fallback(root, msg) {
	root.append(h('div', { class: 'm7-fallback' }, msg));
	return { start() {}, stop() {}, destroy() { root.replaceChildren(); } };
}

export async function mount(root) {
	if (!document.querySelector('style[data-mod="m7-ngon"]')) document.head.append(h('style', { 'data-mod': 'm7-ngon' }, STYLE));
	root.classList.add('m-m7-ngon');
	if (!hasWebGL()) return fallback(root, 'This 3D figure needs WebGL.');
	let THREE, OrbitControls;
	try {
		THREE = await import('three');
		({ OrbitControls } = await import('three/addons/controls/OrbitControls.js'));
	} catch (e) { return fallback(root, 'The 3D view could not load.'); }

	// ---------------------------------------------------------------- renderer, camera, controls
	const narrow = (root.clientWidth || innerWidth) < 560;
	const stageEl = h('div', { class: 'm7-stage' });
	stageEl.style.aspectRatio = narrow ? '1' : '1.6';
	root.append(stageEl);
	let renderer;
	try { renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'low-power' }); }
	catch (e) { stageEl.remove(); return fallback(root, 'This 3D figure needs WebGL.'); }
	renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
	renderer.setClearColor(0xffffff, 1);
	stageEl.append(renderer.domElement);
	const phaseEl = h('div', { class: 'm7-phase' });
	stageEl.append(phaseEl);

	const scene = new THREE.Scene();
	const camera = new THREE.PerspectiveCamera(32, 1.6, 0.1, 60);
	const controls3 = new OrbitControls(camera, renderer.domElement);
	controls3.enableZoom = false; controls3.enablePan = false; controls3.enableDamping = false;
	controls3.rotateSpeed = 0.7;
	let autoCam = true;
	controls3.addEventListener('start', () => { autoCam = false; });
	controls3.addEventListener('change', () => requestRender());

	scene.add(new THREE.HemisphereLight(0xffffff, 0xc9cfdb, 2.2));
	const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(2, 4, 3); scene.add(sun);

	const V3 = a => new THREE.Vector3(a[0], a[1], a[2]);
	const disposables = [];
	const keep = o => (disposables.push(o), o);

	// ---------------------------------------------------------------- cage meshes
	const cage = new THREE.Group(); scene.add(cage);
	const fillMat = keep(new THREE.MeshBasicMaterial({ color: 0xE6E6E6, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }));
	const cutMat = keep(new THREE.MeshLambertMaterial({ color: 0xF26B6B, side: THREE.DoubleSide, transparent: true, opacity: 0.62, depthWrite: false }));
	const hiMat = { ngon: keep(new THREE.MeshBasicMaterial({ color: 0xCDEBCF, transparent: true, opacity: 0.6, side: THREE.DoubleSide, depthWrite: false })) };
	hiMat.quad = keep(hiMat.ngon.clone());
	const faceMesh = {};
	for (const f of FACES) {
		const tri = THREE.ShapeUtils.triangulateShape(f.uv.map(p => new THREE.Vector2(p[0], p[1])), []);
		const g = keep(new THREE.BufferGeometry());
		g.setAttribute('position', new THREE.Float32BufferAttribute(f.pts.flat(), 3));
		g.setIndex(tri.flat()); g.computeVertexNormals();
		const m = new THREE.Mesh(g, f.cut ? cutMat : fillMat);
		if (f.cut) m.renderOrder = 1;
		cage.add(m); faceMesh[f.id] = m;
	}
	// thin black edges + vertex dots
	const edgeKey = (a, b) => [a, b].map(p => p.map(v => v.toFixed(3)).join(',')).sort().join('|');
	const edges = new Map(), vset = new Map();
	for (const f of FACES) f.pts.forEach((p, i) => {
		const q = f.pts[(i + 1) % f.pts.length]; edges.set(edgeKey(p, q), [p, q]); vset.set(p.join(','), p);
	});
	const eg = keep(new THREE.BufferGeometry());
	eg.setAttribute('position', new THREE.Float32BufferAttribute([...edges.values()].flat(2), 3));
	const edgeMat = keep(new THREE.LineBasicMaterial({ color: C.ink, transparent: true, opacity: 1 }));
	cage.add(new THREE.LineSegments(eg, edgeMat));
	const dotGeo = keep(new THREE.SphereGeometry(1, 12, 8));
	const inkMat = keep(new THREE.MeshBasicMaterial({ color: C.ink, transparent: true }));
	const dots = new THREE.InstancedMesh(dotGeo, inkMat, vset.size);
	[...vset.values()].forEach((p, i) => dots.setMatrixAt(i, new THREE.Matrix4().compose(V3(p), new THREE.Quaternion(), new THREE.Vector3(0.03, 0.03, 0.03))));
	cage.add(dots);
	// highlighted face: fill + thick outline (cut edges purple)
	const tubeGeo = keep(new THREE.CylinderGeometry(1, 1, 1, 10, 1, true));
	const tubeInk = keep(new THREE.MeshBasicMaterial({ color: C.ink }));
	const tubePurple = keep(new THREE.MeshBasicMaterial({ color: C.purple }));
	const highlight = {};
	for (const mode of ['ngon', 'quad']) {
		const f = FACE(MODES[mode].face), g = new THREE.Group();
		const fm = new THREE.Mesh(faceMesh[f.id].geometry, hiMat[mode]); fm.renderOrder = 2; g.add(fm);
		f.pts.forEach((p, i) => {
			const q = f.pts[(i + 1) % f.pts.length], a = V3(p), b = V3(q), d = b.clone().sub(a);
			const isCut = mode === 'ngon' && (p[1] === TY || q[1] === TY);
			const t = new THREE.Mesh(tubeGeo, isCut ? tubePurple : tubeInk);
			t.position.copy(a).add(b).multiplyScalar(0.5);
			t.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
			t.scale.set(0.016, d.length(), 0.016);
			g.add(t);
		});
		g.visible = false; cage.add(g); highlight[mode] = g;
	}

	// ---------------------------------------------------------------- camera views
	const home = { pos: new THREE.Vector3(), tgt: new THREE.Vector3(0, -0.05, 0) };
	const focus = { ngon: { pos: new THREE.Vector3(), tgt: new THREE.Vector3() }, quad: { pos: new THREE.Vector3(), tgt: new THREE.Vector3() } };
	function fitViews() {
		const asp = camera.aspect, tv = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
		const dist = (wd, ht) => Math.max(ht, wd / asp) / 2 / tv;
		home.pos.copy(new THREE.Vector3(0.62, 0.48, 1).normalize().multiplyScalar(dist(3.5, 3.0) * 1.05)).add(home.tgt);
		focus.ngon.tgt.set(0, 0, Z); focus.ngon.pos.set(0.12, 0.08, Z + dist(2 * X * 1.3, 2 * Y * 1.5));
		focus.quad.tgt.set(X, 0, 0); focus.quad.pos.set(X + dist(2 * Z * 1.45, 2 * Y * 1.5), 0.08, 0.12);
	}
	function setCam(pos, tgt) { camera.position.copy(pos); controls3.target.copy(tgt); camera.lookAt(tgt); }

	// ---------------------------------------------------------------- walk visuals (one cycle)
	const sphGeo = keep(new THREE.SphereGeometry(1, 32, 20));
	const discGeo = keep(new THREE.CircleGeometry(1, 64));
	const ringGeo = keep(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 65 }, (_, i) => new THREE.Vector3(Math.cos(i / 64 * 2 * Math.PI), Math.sin(i / 64 * 2 * Math.PI), 0))));
	const seeds = { ngon: goodSeeds('ngon'), quad: goodSeeds('quad') };
	let mode = 'ngon', seedIdx = 0, cyc = null;

	// Flat walk sphere like the 2D figures: light-cyan disc with a teal rim (no shading).
	function flatSphereMat() {
		return new THREE.ShaderMaterial({
			transparent: true, depthWrite: false, opacity: 0,
			uniforms: { uOp: { value: 0 }, uFill: { value: new THREE.Color(0xE4FFFF) }, uRim: { value: new THREE.Color(0x4EBFBF) } },
			vertexShader: 'varying vec3 vN; varying vec3 vV; void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }',
			fragmentShader: 'uniform float uOp; uniform vec3 uFill; uniform vec3 uRim; varying vec3 vN; varying vec3 vV; void main(){ float f = 1.0 - abs(dot(normalize(vN), normalize(vV))); float k = smoothstep(0.80, 0.90, f); gl_FragColor = vec4(mix(uFill, uRim, k), uOp * mix(0.75, 2.4, k)); }',
		});
	}
	function makeLine(n, color, opacity = 1) {
		const g = new THREE.BufferGeometry();
		g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
		const m = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
		const l = new THREE.Line(g, m); l.frustumCulled = false; return l;
	}
	/** Show the polyline pts up to parameter k (0..pts.length-1, fractional: partial last segment). */
	function setLine(line, pts, k) {
		const a = line.geometry.attributes.position, n = Math.max(0, Math.min(pts.length - 1, k));
		const i0 = Math.floor(n), fr = n - i0;
		for (let i = 0; i <= i0; i++) a.setXYZ(i, pts[i][0], pts[i][1], pts[i][2]);
		let cnt = i0 + 1;
		if (fr > 0 && i0 + 1 < pts.length) { const p = pts[i0], q = pts[i0 + 1]; a.setXYZ(cnt++, p[0] + (q[0] - p[0]) * fr, p[1] + (q[1] - p[1]) * fr, p[2] + (q[2] - p[2]) * fr); }
		a.needsUpdate = true; line.geometry.setDrawRange(0, k <= 0 ? 0 : cnt);
		return cnt > 0 ? (fr > 0 && i0 + 1 < pts.length ? a.array.slice(3 * (cnt - 1), 3 * cnt) : pts[i0]) : pts[0];
	}

	function buildCycle(rec) {
		const g = new THREE.Group(); scene.add(g);
		const own = [], labels = [];
		const mk = (geo, mat) => { own.push(mat); const m = new THREE.Mesh(geo, mat); g.add(m); return m; };
		const f = rec.w.land.face, lift = 0.004;
		// 3D walk
		const sph = rec.w.spheres.map(s => {
			const m = mk(sphGeo, flatSphereMat());
			m.onBeforeRender = (r, sc, cam, geo, mat) => { mat.uniforms.uOp.value = mat.opacity; };
			m.position.set(...s.c); m.renderOrder = 3; return { m, r: s.r };
		});
		const P3 = [...rec.w.spheres.map(s => s.c), rec.w.end, rec.w.land.x];
		const path3 = makeLine(P3.length + 1, C.ink); g.add(path3); own.push(path3.material, path3.geometry);
		const head = mk(dotGeo, new THREE.MeshBasicMaterial({ color: C.ink, transparent: true }));
		const landDot = mk(dotGeo, new THREE.MeshBasicMaterial({ color: C.ink, transparent: true }));
		landDot.position.set(...toFace(f, rec.xl, lift * 2));
		const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), V3(f.n));
		// nested 2D walk or analytic coordinates
		let circ = [], path2 = null, P2 = null, targets = [];
		const lab = (txt) => { const el = h('div', { class: 'm7-lab' }, txt); el.style.opacity = 0; stageEl.append(el); labels.push(el); return el; };
		if (rec.w2) {
			circ = rec.w2.circles.map(c => {
				const d = mk(discGeo, new THREE.MeshBasicMaterial({ color: C.blue, transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }));
				d.position.set(...toFace(f, c.c, lift)); d.quaternion.copy(q); d.renderOrder = 4;
				const rm = new THREE.LineBasicMaterial({ color: C.blue, transparent: true, opacity: 0 }); own.push(rm);
				const ring = new THREE.Line(ringGeo, rm); ring.position.copy(d.position); ring.quaternion.copy(q); ring.renderOrder = 5; g.add(ring);
				return { d, ring, r: c.r };
			});
			P2 = [...rec.w2.circles.map(c => toFace(f, c.c, lift * 1.5)), toFace(f, rec.w2.end, lift * 1.5), toFace(f, rec.w2.x, lift * 1.5)];
			path2 = makeLine(P2.length + 1, C.ink); g.add(path2); own.push(path2.material, path2.geometry);
			const n = f.uv.length, j = rec.w2.edge;
			targets = [[f.pts[j], 1 - rec.w2.t], [f.pts[(j + 1) % n], rec.w2.t]];
		} else {
			targets = f.pts.map((p, i) => [p, rec.wq[i]]);
			P2 = targets.map(([p]) => p);
			path2 = targets.map(() => { const l = makeLine(2, C.blue, 0.9); g.add(l); own.push(l.material, l.geometry); return l; });
		}
		const marks = targets.map(([p, w]) => {
			const m = mk(sphGeo, new THREE.MeshPhongMaterial({ color: C.blue, transparent: true, shininess: 60 }));
			m.position.set(...p); m.renderOrder = 6;
			return { m, w, el: lab(w.toFixed(2)), p: V3(p) };
		});
		const end2 = mk(dotGeo, new THREE.MeshBasicMaterial({ color: C.ink, transparent: true }));
		if (rec.w2) end2.position.set(...toFace(f, rec.w2.x, lift * 2));
		end2.visible = !!rec.w2;

		// timeline (seconds)
		const T3 = 0.42, n3 = sph.length, tA0 = 0.5, tA1 = tA0 + n3 * T3 + 0.3;
		const tF0 = tA1 + 0.35, tF1 = tF0 + 1.1;
		const T2 = 0.45, n2 = circ.length, t20 = tF1 + 0.1, t21 = t20 + (rec.w2 ? n2 * T2 + 0.3 : 0.9);
		const tW1 = t21 + 0.6, tH = tW1 + 2.8, tU1 = tH + 1.2, dur = tU1 + 0.25;
		const camFrom = { pos: camera.position.clone(), tgt: controls3.target.clone() };
		const pos = new THREE.Vector3(), tgt = new THREE.Vector3();

		function apply(t, still = false) {
			const kF = still ? 0.25 : ease(cl((t - tF0) / (tF1 - tF0))) * (1 - ease(cl((t - tH) / (tU1 - tH))));
			const out = still ? 1 : 1 - cl((t - tH - 0.4) / 0.6);
			// 3D walk: spheres grow one by one, the path follows
			sph.forEach((s, i) => {
				const k = cl((t - tA0 - i * T3) / (T3 * 0.85));
				s.m.scale.setScalar(Math.max(1e-4, s.r * easeBack(k)));
				s.m.material.opacity = (k > 0 ? 0.36 : 0) * (1 - 0.85 * kF) * out;
				s.m.visible = k > 0;
			});
			const kp = still ? P3.length : cl((t - tA0) / (n3 * T3)) * n3 + cl((t - tA0 - n3 * T3) / 0.3) * 2;
			const hp = setLine(path3, P3, kp);
			path3.material.opacity = 0.85 * (1 - 0.6 * kF) * out;
			head.position.set(hp[0], hp[1], hp[2]); head.scale.setScalar(0.035); head.material.opacity = (t < tA1 && !still ? 1 : 0);
			const kl = still ? 1 : easeBack(cl((t - tA1 + 0.3) / 0.35));
			landDot.scale.setScalar(Math.max(1e-4, 0.045 * kl)); landDot.material.opacity = out;
			// focus: dim the rest of the cage, raise the face
			edgeMat.opacity = 1 - 0.7 * kF; inkMat.opacity = 1 - 0.7 * kF;
			fillMat.opacity = 0.32 * (1 - 0.6 * kF); cutMat.opacity = 0.92 - 0.55 * kF;
			hiMat[mode].opacity = 0.22 + 0.68 * kF;
			// 2D walk in the face plane, or analytic coordinates
			if (rec.w2) {
				circ.forEach((c, i) => {
					const k = cl((t - t20 - i * T2) / (T2 * 0.85));
					const s = Math.max(1e-4, c.r * easeBack(k));
					c.d.scale.setScalar(s); c.ring.scale.setScalar(s);
					c.d.material.opacity = (k > 0 ? 0.16 : 0) * out; c.ring.material.opacity = (k > 0 ? 0.9 : 0) * out;
				});
				const k2 = still ? P2.length : cl((t - t20) / (n2 * T2)) * n2 + cl((t - t20 - n2 * T2) / 0.3) * 2;
				setLine(path2, P2, k2); path2.material.opacity = out;
				end2.scale.setScalar(0.04 * easeBack(still ? 1 : cl((t - t21 + 0.25) / 0.3))); end2.material.opacity = out;
			} else {
				const kq = still ? 1 : ease(cl((t - t20) / 0.8));
				path2.forEach((l, i) => { setLine(l, [rec.w.land.x, P2[i]], kq); l.material.opacity = 0.9 * out; });
			}
			const kw = still ? 1 : easeBack(cl((t - t21) / 0.6));
			marks.forEach(m => {
				m.m.scale.setScalar(Math.max(1e-4, (0.035 + 0.085 * m.w) * kw)); m.m.material.opacity = out;
				m.el.style.opacity = String(cl(kw) * out);
			});
			// camera (only while the reader has not taken over)
			if (!still && autoCam) {
				const kb = ease(cl(t / 0.8));
				pos.lerpVectors(camFrom.pos, home.pos, kb).lerp(focus[mode].pos, kF);
				tgt.lerpVectors(camFrom.tgt, home.tgt, kb).lerp(focus[mode].tgt, kF);
				setCam(pos, tgt);
			}
			phaseEl.textContent = still ? '' : t < tA0 ? '' : t < tF0 ? '3D walk' : t < tH ? (rec.w2 ? (t < t21 ? `2D walk in the ${f.uv.length}-gon` : 'weights on the edge') : 'quad: closed-form weights') : '';
		}
		function placeLabels() {
			const w = stageEl.clientWidth, hgt = stageEl.clientHeight, v = new THREE.Vector3();
			camera.updateMatrixWorld();
			for (const m of marks) {
				v.copy(m.p).project(camera);
				const x = (v.x + 1) / 2 * w, y = (1 - v.y) / 2 * hgt;
				m.el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, calc(-100% - ${8 + 40 * m.w}px))`;
			}
		}
		function dispose() {
			scene.remove(g); own.forEach(o => o.dispose()); labels.forEach(el => el.remove());
		}
		return { dur, apply, placeLabels, dispose };
	}

	function newCycle() {
		cyc?.dispose();
		const list = seeds[mode];
		const rec = list[seedIdx++ % list.length];
		highlight.ngon.visible = mode === 'ngon'; highlight.quad.visible = mode === 'quad';
		cyc = buildCycle(rec); t = 0;
		if (reducedMotion) cyc.apply(0, true);
	}

	// ---------------------------------------------------------------- render loop
	let started = false, raf = 0, last = 0, t = 0, pending = 0;
	function render() { cyc?.placeLabels(); renderer.render(scene, camera); }
	function requestRender() { if (!pending) pending = requestAnimationFrame(() => { pending = 0; render(); }); }
	function frame(ts) {
		raf = 0;
		if (!started) return;
		const dt = last ? Math.min(0.05, (ts - last) / 1000) : 1 / 60; last = ts;
		t += dt;
		if (t >= cyc.dur) newCycle();
		cyc.apply(t);
		render();
		raf = requestAnimationFrame(frame);
	}
	function play() { if (started && !reducedMotion && !raf) { last = 0; raf = requestAnimationFrame(frame); } }

	function resize() {
		const w = Math.max(1, stageEl.clientWidth), hgt = Math.max(1, stageEl.clientHeight);
		renderer.setSize(w, hgt, false);
		camera.aspect = w / hgt; camera.updateProjectionMatrix();
		fitViews();
		if (reducedMotion || !started) { if (autoCam && t === 0) setCam(home.pos, home.tgt); }
		requestRender();
	}
	const ro = new ResizeObserver(resize); ro.observe(stageEl);
	fitViews(); setCam(home.pos, home.tgt);
	resize();

	// ---------------------------------------------------------------- controls
	const row = controls(root);
	segmented(row, [{ value: 'ngon', label: 'N-gon' }, { value: 'quad', label: 'quad' }], mode, v => { mode = v; seedIdx = 0; autoCam = true; newCycle(); requestRender(); });
	button(row, 'Walk', () => { autoCam = true; newCycle(); requestRender(); play(); });
	newCycle();
	requestRender();

	return {
		start() { started = true; play(); requestRender(); },
		stop() { started = false; cancelAnimationFrame(raf); raf = 0; cancelAnimationFrame(pending); pending = 0; },
		destroy() {
			this.stop(); ro.disconnect(); cyc?.dispose(); controls3.dispose();
			disposables.forEach(o => o.dispose?.()); dots.dispose(); renderer.dispose(); renderer.forceContextLoss?.();
			root.replaceChildren();
		},
	};
}

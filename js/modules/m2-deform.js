// m2-deform: harmonic-coordinate cage deformation of the paper's 2D shapes (Starfish / Key / Octopus).
// Weights of every mesh vertex come from walk on spheres (runWalks, GPU when available), refined progressively;
// dragging a cage vertex moves the shape it holds.
import { Cage2D, pointSeed } from '../core/wos2d.js';
import { runWalks } from '../core/gpu-wos.js';
import {
	C, reducedMotion, loadJSON, h, makeStage, makeView, begin, drawDomain, drawCage, drawMesh, meshBoundary,
	onPointer, makeLoop, controls, button, segmented, stat, hint,
} from '../core/ui.js';

const NAME = 'm2-deform';
const STYLE = `
.m-m2-deform .hint { top: auto; bottom: 10px; }
.m-m2-deform .stat b { min-width: 4ch; text-align: center; }
`;

const SHAPES = {
	star: { file: 'assets/data/star2d.json', label: 'Starfish', fill: C.star },
	key: { file: 'assets/data/key2d.json', label: 'Key', fill: '#F6E3B4', rotate: true },
	octo: { file: 'assets/data/octo2d.json', label: 'Octopus', fill: '#E6D6EE' },
};
const TARGET_WALKS = 1024;     // walks per mesh vertex when converged
const PASS_MS = 10;            // budget of one refinement pass (runWalks is synchronous: read back included)

const ease = {
	inOut: t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
};
const clamp01 = x => Math.max(0, Math.min(1, x));

function injectStyle() {
	if (document.querySelector(`style[data-mod="${NAME}"]`)) return;
	document.head.append(h('style', { 'data-mod': NAME }, STYLE));
}

// the key is stored upright; lay it on its side (a +90 degree rotation keeps loop orientation)
const rot = p => [1 - p[1], p[0]];

const cache = new Map();
async function loadShape(id) {
	if (cache.has(id)) return cache.get(id);
	const s = SHAPES[id];
	const d = await loadJSON(s.file);
	const tf = s.rotate ? rot : p => p;
	const loops = d.loops.map(l => l.map(tf));
	const verts = d.verts.map(tf);
	const cage = Cage2D.fromLoops(loops);
	const xs = cage.verts.map(p => p[0]), ys = cage.verts.map(p => p[1]);
	const m = 0.06;
	const box = [Math.min(...xs) - m, Math.min(...ys) - m, Math.max(...xs) + m, Math.max(...ys) + m];
	const cen = cage.verts.reduce((a, p) => [a[0] + p[0] / cage.verts.length, a[1] + p[1] / cage.verts.length], [0, 0]);
	const shape = { id, ...s, cage, verts, tris: d.tris, boundary: meshBoundary(d.tris), box, cen };
	cache.set(id, shape);
	return shape;
}

/** A few well-spread cage vertices far from the centre (arm tips) for the "alive" wiggle. */
function wiggleVerts(shape, n = 3) {
	const { cage, cen } = shape;
	const dist = cage.verts.map((p, i) => [Math.hypot(p[0] - cen[0], p[1] - cen[1]), i]).sort((a, b) => b[0] - a[0]);
	const out = [];
	for (const [, i] of dist) {
		const p = cage.verts[i];
		if (out.every(j => Math.hypot(cage.verts[j][0] - p[0], cage.verts[j][1] - p[1]) > 0.35)) out.push(i);
		if (out.length >= n) break;
	}
	return out;
}

export async function mount(root) {
	injectStyle();
	root.classList.add('m-' + NAME);

	const narrow = root.clientWidth < 560;
	const stage = makeStage(root, { aspect: narrow ? 1.05 : 1.5, names: ['ink'] });
	const view = makeView(stage, [0, 0, 1, 1], narrow ? 8 : 16);
	const ink = stage.ctx('ink'), el = stage.canvases.ink;

	const ctl = controls(root);
	const seg = segmented(ctl, Object.entries(SHAPES).map(([value, s]) => ({ value, label: s.label })), 'star', id => select(id));
	button(ctl, 'Reset', () => { interacted(); resetCage(); });
	const sN = stat(ctl, 'walks / point');
	const hn = hint(stage, 'Drag a cage vertex');
	let hinted = false;
	function interacted() { if (!hinted) { hinted = true; hn.hide(); } }

	// ---------------------------------------------------------------- state
	let S = null;                 // current shape
	let cv = [];                  // deformed cage vertices
	let Wsum, cnt, walksDone = 0, pass = 0, K = 16;
	let def = [];                 // deformed mesh vertices
	let dirty = true, running = false;
	let active = -1, hover = -1, grabOff = [0, 0];
	let tween = null;             // {from, t, dur}
	let wig = null;               // {verts, t, dur, base}
	let token = 0;

	async function select(id) {
		const my = ++token;
		const shape = await loadShape(id);
		if (my !== token) return;
		S = shape;
		seg.set(id);
		view.box = S.box; view.fit();
		cv = S.cage.verts.map(p => [p[0], p[1]]);
		const P = S.verts.length, V = S.cage.verts.length;
		Wsum = new Float32Array(P * V); cnt = new Uint32Array(P);
		walksDone = 0; pass = 0;
		def = S.verts.map(p => [p[0], p[1]]);
		active = hover = -1; tween = null; wig = null;
		refine(PASS_MS * 1.6);            // first estimate right away
		if (!reducedMotion) wig = { verts: wiggleVerts(S), t: 0, dur: 2.8, delay: 0.35 };
		dirty = true;
		if (!running) draw();
	}

	/** One refinement pass: K more walks for every mesh vertex, with fresh per-pass seeds. */
	function refine(budget = PASS_MS) {
		if (!S || walksDone >= TARGET_WALKS) return;
		const { cage, verts } = S, P = verts.length, V = cage.verts.length;
		const k = Math.min(K, TARGET_WALKS - walksDone);
		const sd = new Int32Array(P);
		for (let i = 0; i < P; i++) sd[i] = pointSeed(pass * 7919 + 101, i);
		const t0 = performance.now();
		const res = runWalks(cage, verts, k, { seeds: sd });
		const dt = performance.now() - t0;
		for (let i = 0; i < P; i++) {
			for (let j = 0; j < k; j++) {
				const c = 4 * (i * k + j), f = res.land[c];
				if (f < 0) continue;
				const [a, b] = cage.segs[f], t = res.land[c + 1];
				Wsum[i * V + a] += 1 - t; Wsum[i * V + b] += t; cnt[i]++;
			}
		}
		walksDone += k; pass++;
		// adapt the pass size to the budget (the call is synchronous, so dt is the real cost)
		if (dt > budget && K > 1) K = Math.max(1, K >> 1);
		else if (dt < budget * 0.4 && K < 256) K <<= 1;
		dirty = true;
	}

	/** Deformed mesh: x_i + sum_v W_iv (cv_v - rest_v). Same as sum_v W_iv cv_v for exact weights (linear
	 *  precision), but the Monte Carlo noise then scales with the deformation instead of shaking the rest pose. */
	function deform() {
		const { cage, verts } = S, P = verts.length, V = cage.verts.length, rest = cage.verts;
		const moved = [];
		for (let v = 0; v < V; v++) {
			const dx = cv[v][0] - rest[v][0], dy = cv[v][1] - rest[v][1];
			if (dx || dy) moved.push([v, dx, dy]);
		}
		for (let i = 0; i < P; i++) {
			let x = verts[i][0], y = verts[i][1];
			const n = cnt[i];
			if (n && moved.length) {
				const o = i * V;
				for (const [v, dx, dy] of moved) { const w = Wsum[o + v] / n; x += w * dx; y += w * dy; }
			}
			def[i][0] = x; def[i][1] = y;
		}
	}

	function draw() {
		if (!S) return;
		deform();
		begin(ink, stage);
		drawDomain(ink, view, { verts: cv, segs: S.cage.segs });
		drawMesh(ink, view, def, S.tris, { fill: S.fill, lw: 3, boundary: S.boundary });
		drawCage(ink, view, { verts: cv, segs: S.cage.segs }, { dot: 3.4, highlight: active });
		if (hover >= 0 && hover !== active) {
			const p = view.toPx(cv[hover]);
			ink.strokeStyle = C.ink; ink.lineWidth = 1.5; ink.beginPath(); ink.arc(p[0], p[1], 8, 0, 7); ink.stroke();
		}
		const n = walksDone.toLocaleString('en-US');
		sN.set(n);
		dirty = false;
	}

	function resetCage() {
		wig = null;
		if (reducedMotion) { cv = S.cage.verts.map(p => [p[0], p[1]]); dirty = true; if (!running) draw(); return; }
		tween = { from: cv.map(p => [p[0], p[1]]), t: 0, dur: 0.5 };
	}

	// ---------------------------------------------------------------- interaction
	const pxDist = (a, b) => { const p = view.toPx(a), s = view.toPx(b); return Math.hypot(p[0] - s[0], p[1] - s[1]); };
	function nearest(p, rad) {
		let best = -1, bd = rad;
		cv.forEach((q, i) => { const d = pxDist(p, q); if (d < bd) { bd = d; best = i; } });
		return best;
	}
	function clampToStage(p) {
		const b = view.stageBox(), m = 6 / view.s;
		return [Math.min(b[2] - m, Math.max(b[0] + m, p[0])), Math.min(b[3] - m, Math.max(b[1] + m, p[1]))];
	}
	const detach = onPointer(el, view, {
		down(p, e) {
			if (!S) return;
			interacted();
			const touch = e.pointerType !== 'mouse';
			const v = nearest(p, touch ? 28 : 16);
			if (v < 0) return;
			wig = null; tween = null;
			active = v; grabOff = [cv[v][0] - p[0], cv[v][1] - p[1]];
			el.style.cursor = 'grabbing';
			dirty = true; if (!running) draw();
		},
		move(p) {
			if (active < 0) return;
			cv[active] = clampToStage([p[0] + grabOff[0], p[1] + grabOff[1]]);
			dirty = true; if (!running) draw();
		},
		up() { active = -1; el.style.cursor = ''; dirty = true; if (!running) draw(); },
		hover(p) {
			const v = nearest(p, 16);
			if (v !== hover) { hover = v; dirty = true; if (!running) draw(); }
			el.style.cursor = v >= 0 ? 'grab' : 'default';
		},
	});
	el.addEventListener('pointerleave', () => { if (hover >= 0) { hover = -1; dirty = true; if (!running) draw(); } });

	// ---------------------------------------------------------------- loop
	const loop = makeLoop(dt => {
		if (!S) return;
		if (walksDone < TARGET_WALKS) refine();
		if (tween) {
			tween.t += dt;
			const e = ease.inOut(clamp01(tween.t / tween.dur)), rest = S.cage.verts;
			cv = tween.from.map((p, i) => [p[0] + (rest[i][0] - p[0]) * e, p[1] + (rest[i][1] - p[1]) * e]);
			if (tween.t >= tween.dur) tween = null;
			dirty = true;
		}
		if (wig && walksDone > 0) {
			wig.t += dt;
			const u = (wig.t - wig.delay) / wig.dur;
			if (u >= 0) {
				const rest = S.cage.verts;
				const env = Math.sin(Math.PI * clamp01(u)) ** 2, A = 0.055 * Math.min(1, (S.box[2] - S.box[0]));
				wig.verts.forEach((v, j) => {
					const r = rest[v], dx = r[0] - S.cen[0], dy = r[1] - S.cen[1], L = Math.hypot(dx, dy) || 1;
					const s = A * env * Math.sin(2 * Math.PI * (1.15 * (wig.t - wig.delay)) + j * 2.1);
					cv[v] = [r[0] - dy / L * s + dx / L * 0.4 * Math.abs(s), r[1] + dx / L * s + dy / L * 0.4 * Math.abs(s)];
				});
				if (u >= 1) { wig.verts.forEach(v => { cv[v] = [S.cage.verts[v][0], S.cage.verts[v][1]]; }); wig = null; }
				dirty = true;
			}
		}
		if (dirty) draw();
	});
	stage.onResize(() => { dirty = true; if (!running && S) draw(); });

	await select('star');

	return {
		start() { running = true; loop.start(); },
		stop() { running = false; loop.stop(); },
		destroy() { running = false; loop.stop(); detach(); root.textContent = ''; },
	};
}

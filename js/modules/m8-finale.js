// m8-finale: "Cut it". Swipe across the starfish. The knife advances along the swipe in steps (slit cage);
// at every step each stored walk is tested against the new cut piece with its 8-DOP (check_kernel), walks
// landing on a modified segment get an on-face update, and invalidated walks are replayed with their seeds on
// the new cage (GPU). When the knife leaves the cage, cage and shape split and the smaller piece drifts away.
import {
	C, reducedMotion, loadJSON, loadSprites, h, makeStage, makeView, begin, drawSphere, meshBoundary,
	onPointer, controls, button, stat, hint,
} from '../core/ui.js';
import { Cage2D, slitCage, walk, pointSeed, firstHitStep, KDOP8_AXES } from '../core/wos2d.js';
import { runWalks, gpuAvailable } from '../core/gpu-wos.js';

const MOVE = 0.34, PAUSE = 0.14, DRIFT = 1.25;
const AX = KDOP8_AXES;
const DEMO = { A: [0.47, 0.2], B: [0.78, 0.37] };

const STYLE = `
.m-m8-finale .stage canvas.layer:last-child { cursor: crosshair; }
.m-m8-finale .controls .stat { min-width: 70px; }
.m-m8-finale .m8-step b { color: var(--muted); }
`;

const ease = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const easeOut = t => 1 - Math.pow(1 - t, 3);
const easeOutBack = t => { const c1 = 1.4, c3 = c1 + 1; return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2); };
const clamp01 = t => Math.max(0, Math.min(1, t));
const lerp2 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
const cr = (ax, ay, bx, by) => ax * by - ay * bx;

// rigid transform {a, x, y}: p -> R(a) p + (x, y)
const xf = (tr, p) => { const c = Math.cos(tr.a), s = Math.sin(tr.a); return [c * p[0] - s * p[1] + tr.x, s * p[0] + c * p[1] + tr.y]; };
const ixf = (tr, q) => { const x = q[0] - tr.x, y = q[1] - tr.y, c = Math.cos(tr.a), s = Math.sin(tr.a); return [c * x + s * y, -s * x + c * y]; };

function polyArea(L) { let a = 0; for (let i = 0; i < L.length; i++) { const p = L[i], q = L[(i + 1) % L.length]; a += p[0] * q[1] - q[0] * p[1]; } return a / 2; }
function polyCentroid(L) {
	let a = 0, cx = 0, cy = 0;
	for (let i = 0; i < L.length; i++) {
		const p = L[i], q = L[(i + 1) % L.length], w = p[0] * q[1] - q[0] * p[1];
		a += w; cx += (p[0] + q[0]) * w; cy += (p[1] + q[1]) * w;
	}
	return Math.abs(a) < 1e-12 ? L[0] : [cx / (3 * a), cy / (3 * a)];
}

/** Parameter interval [t0, t1] of segment a-b inside triangle pqr (Cyrus-Beck), or null. */
function clipSegTri(a, b, p, q, r) {
	let t0 = 0, t1 = 1;
	const dx = b[0] - a[0], dy = b[1] - a[1];
	const sg = Math.sign(cr(q[0] - p[0], q[1] - p[1], r[0] - p[0], r[1] - p[1])) || 1;
	for (const [u, v] of [[p, q], [q, r], [r, p]]) {
		const ex = v[0] - u[0], ey = v[1] - u[1];
		const fa = sg * cr(ex, ey, a[0] - u[0], a[1] - u[1]), fd = sg * cr(ex, ey, dx, dy);
		if (Math.abs(fd) < 1e-14) { if (fa < 0) return null; continue; }
		const tt = -fa / fd;
		if (fd > 0) t0 = Math.max(t0, tt); else t1 = Math.min(t1, tt);
		if (t0 > t1) return null;
	}
	return t1 - t0 > 1e-9 ? [t0, t1] : null;
}

/** 8-DOP (lo/hi at offset o) vs segment a-b: bvHitsSegment of wos2d.js on the packed GPU arrays. */
function bvHit(lo, hi, o, a, b) {
	for (let k = 0; k < 4; k++) {
		const ax = AX[k], qa = ax[0] * a[0] + ax[1] * a[1], qb = ax[0] * b[0] + ax[1] * b[1];
		if (hi[o + k] < Math.min(qa, qb) || lo[o + k] > Math.max(qa, qb)) return false;
	}
	let nx = b[1] - a[1], ny = -(b[0] - a[0]);
	const ln = Math.hypot(nx, ny);
	if (ln < 1e-30) return true;
	nx /= ln; ny /= ln;
	const off = nx * a[0] + ny * a[1];
	const cen = nx * 0.5 * (lo[o] + hi[o]) + ny * 0.5 * (lo[o + 1] + hi[o + 1]);
	const rad = Math.abs(nx) * 0.5 * (hi[o] - lo[o]) + Math.abs(ny) * 0.5 * (hi[o + 1] - lo[o + 1]);
	return !(cen - rad > off || cen + rad < off);
}

/** Final cage of a cut that exits through segment g: the slit cage with its tip on g, split into two loops. */
function splitCage(base, plan) {
	const sl = slitCage(base, plan.f, plan.alpha, plan.X);
	const c = sl.cage, n = base.segs.length;
	const iT = sl.verts.T, iT2 = c.verts.push([plan.X[0], plan.X[1]]) - 1;
	const [vg, vg1] = c.segs[plan.g];
	c.segs[plan.g] = [vg, iT2];          // v_g -> X (second copy)
	c.segs[n + 1] = [iT2, sl.verts.E2];  // X -> E'
	c.segs.push([iT, vg1]);              // n+3: X -> v_{g+1}
	return c;
}

export async function mount(root) {
	if (!document.querySelector('style[data-mod="m8-finale"]')) document.head.append(h('style', { 'data-mod': 'm8-finale' }, STYLE));
	root.classList.add('m-m8-finale');
	const [D, sprites] = await Promise.all([loadJSON('assets/data/star2d.json'), loadSprites().catch(() => ({}))]);

	const gpu = gpuAvailable();
	const K = gpu ? 64 : 24;
	const V = D.verts, T = D.tris, BND = meshBoundary(T);
	const SEEDS = V.map((_, i) => pointSeed(7, i));

	// ---------------------------------------------------------------- DOM
	const narrow = (root.clientWidth || innerWidth) < 560;
	const stage = makeStage(root, { aspect: narrow ? 1 : 1.55, names: ['ink'] });
	const view = makeView(stage, [-0.07, -0.09, 1.07, 1.07], 6);
	const ctx = stage.ctx('ink');
	const hintUI = hint(stage, 'Swipe across an arm');
	const row = controls(root);
	const sU = stat(row, 'reused', { color: C.blue });
	const sR = stat(row, 're-walked', { color: C.red });
	const sO = stat(row, 'on-face', { color: C.amber });
	const sS = stat(row, 'step'); sS.el.classList.add('m8-step');
	button(row, 'Reset', () => reset());

	// ---------------------------------------------------------------- pieces
	function makePiece(loop, cutE, chords, tr) {
		if (polyArea(loop) < 0) { loop = loop.slice().reverse(); cutE = cutE.slice(0, -1).reverse().concat(cutE.slice(-1)); }
		const cage = Cage2D.fromLoop(loop);
		const ids = [];
		V.forEach((p, i) => { if (cage.contains(p)) ids.push(i); });
		return { loop, cutE, chords, tr: { ...tr }, cage, ids, res: null, anim: null, area: Math.abs(polyArea(loop)) };
	}
	const loop0 = D.loops[0].map(p => [p[0], p[1]]);
	function computeRes(P) {
		P.res = runWalks(P.cage, P.ids.map(i => V[i]), K, { seeds: P.ids.map(i => SEEDS[i]) });
	}
	const first = makePiece(loop0, loop0.map(() => false), [], { a: 0, x: 0, y: 0 });
	computeRes(first);
	const res0 = { land: first.res.land.slice(), lo: first.res.lo.slice(), hi: first.res.hi.slice() };

	let pieces = [first];
	let cut = null;          // active cut
	let trail = null;        // {a, b, alpha, finger}
	let demo = null;         // ghost swipe {wait, t}
	let fx = [];             // re-walk spheres shown briefly {piece, sph, land, t}
	let tint = new Float32Array(V.length), tintA = 0, tintPiece = null;
	let hintTimer = 0;

	function curTr(P) {
		const an = P.anim;
		if (!an) return P.tr;
		const k = clamp01(an.t / an.dur);
		const kt = reducedMotion ? 1 : easeOut(k), kr = reducedMotion ? 1 : easeOutBack(k);
		const da = an.DA * kr, c = Math.cos(da), s = Math.sin(da);
		const tx = an.base.x - an.c[0], ty = an.base.y - an.c[1];
		return { a: an.base.a + da, x: c * tx - s * ty + an.c[0] + an.DT[0] * kt, y: s * tx + c * ty + an.c[1] + an.DT[1] * kt };
	}

	// ---------------------------------------------------------------- planning a cut
	/** Chord of the swipe line (rest frame of P) through P's cage that best matches the swipe A->B. */
	function planCut(P, A, B) {
		const d = [B[0] - A[0], B[1] - A[1]], len = Math.hypot(d[0], d[1]);
		if (len < 0.05) return { ok: false, reason: 0 };
		const L = P.loop, m = L.length, hits = [];
		for (let i = 0; i < m; i++) {
			const p = L[i], q = L[(i + 1) % m], e = [q[0] - p[0], q[1] - p[1]];
			const den = cr(d[0], d[1], e[0], e[1]);
			if (Math.abs(den) < 1e-12) continue;
			const ap = [p[0] - A[0], p[1] - A[1]];
			const u = cr(ap[0], ap[1], e[0], e[1]) / den, s = cr(ap[0], ap[1], d[0], d[1]) / den;
			if (s < 0 || s >= 1) continue;
			if (s < 1e-5 || s > 1 - 1e-5) return planCut(P, [A[0] + 1e-3 * d[1] / len, A[1] - 1e-3 * d[0] / len], [B[0] + 1e-3 * d[1] / len, B[1] - 1e-3 * d[0] / len]);
			hits.push({ u, f: i, s });
		}
		hits.sort((x, y) => x.u - y.u);
		let best = null;
		for (let j = 0; j + 1 < hits.length; j++) {
			const h0 = hits[j], h1 = hits[j + 1];
			if (h0.f === h1.f || h1.u - h0.u < 1e-6) continue;
			if (!P.cage.contains(lerp2(A, B, (h0.u + h1.u) / 2))) continue;
			const ov = Math.min(h1.u, 1) - Math.max(h0.u, 0), ratio = ov / (h1.u - h0.u);
			if (ov > 0 && (!best || ratio > best.ratio)) best = { h0, h1, ratio };
		}
		if (!best) return { ok: false, reason: 1 };
		if (best.ratio < 0.45) return { ok: false, reason: 2, score: best.ratio };
		const { h0, h1 } = best;
		const E = lerp2(A, B, h0.u), X = lerp2(A, B, h1.u);
		const f = h0.f, g = h1.f;
		// two loops: A = E, L[f+1..g], X   and   B = X, L[g+1..f], E  (both CCW, the chord closes them)
		const loopA = [E], cutA = [P.cutE[f]];
		for (let k = (f + 1) % m; ; k = (k + 1) % m) { loopA.push(L[k]); cutA.push(P.cutE[k]); if (k === g) break; }
		loopA.push(X); cutA.push(true);
		const loopB = [X], cutB = [P.cutE[g]];
		for (let k = (g + 1) % m; ; k = (k + 1) % m) { loopB.push(L[k]); cutB.push(P.cutE[k]); if (k === f) break; }
		loopB.push(E); cutB.push(true);
		// the chord must go through the shape, with shape on both sides
		const iv = [];
		for (const [a, b, c] of T) { const r = clipSegTri(E, X, V[a], V[b], V[c]); if (r) iv.push(r); }
		iv.sort((x, y) => x[0] - y[0]);
		const merged = [];
		for (const r of iv) { const l = merged[merged.length - 1]; if (l && r[0] <= l[1] + 1e-4) l[1] = Math.max(l[1], r[1]); else merged.push([r[0], r[1]]); }
		const inShape = merged.reduce((s, r) => s + (r[1] - r[0]), 0) * Math.hypot(X[0] - E[0], X[1] - E[1]);
		const cA = Cage2D.fromLoop(loopA);
		let nA = 0; for (const i of P.ids) if (cA.contains(V[i])) nA++;
		if (inShape < 0.02 || nA < 3 || P.ids.length - nA < 3) return { ok: false, reason: 3 };
		return { ok: true, piece: P, score: best.ratio + 1, E, X, f, alpha: h0.s, g, beta: h1.s, loopA, cutA, loopB, cutB, iv: merged };
	}

	const REASONS = ['Swipe across an arm', 'Swipe across an arm', 'Swipe all the way across', 'Cut through the starfish'];
	function feedback(reason) {
		hintUI.set(REASONS[reason] || REASONS[0]); hintUI.el.classList.remove('gone');
		clearTimeout(hintTimer); hintTimer = setTimeout(() => hintUI.hide(), 1800);
	}

	function tryCut(A, B) {
		if (cut) return false;
		let best = null, why = 0;
		for (const P of pieces) {
			if (P.anim) continue;
			const p = planCut(P, ixf(P.tr, A), ixf(P.tr, B));
			if (p.ok) { if (!best || p.score > best.score) best = p; }
			else why = Math.max(why, p.reason);
		}
		if (!best) { feedback(why); return false; }
		startCut(best);
		return true;
	}

	// ---------------------------------------------------------------- the progressive cut
	function startCut(plan) {
		const P = plan.piece;
		if (!P.res) computeRes(P);
		const len = Math.hypot(plan.X[0] - plan.E[0], plan.X[1] - plan.E[1]);
		const N = Math.max(4, Math.min(9, Math.round(len / 0.05)));
		cut = { plan, N, s: 0, phase: 'move', t: 0, tipU: 0, prevCage: P.cage, sumR: 0, sumO: 0 };
		clearTimeout(hintTimer); hintUI.hide();
		tintPiece = P; tint.fill(0);
		if (reducedMotion) {
			for (let s = 1; s <= cut.N; s++) doStep(s);
			cut.tipU = 1; finishCut();
			draw();
		} else kick();
	}

	/** One knife step: classify every walk of the piece against the new cut piece, update, replay re-walks. */
	function doStep(s) {
		const { plan, N } = cut, P = plan.piece, base = P.cage, n = base.segs.length;
		const a = lerp2(plan.E, plan.X, (s - 1) / N), b = lerp2(plan.E, plan.X, s / N);
		let cage, mod;
		if (s < N) {
			cage = slitCage(base, plan.f, plan.alpha, b).cage;
			mod = s === 1 ? new Map([[plan.f, [plan.f, n + 2]]]) : new Map([[n, [n]], [n + 1, [n + 1]]]);
		} else {
			cage = splitCage(base, plan);
			mod = new Map([[n, [n]], [n + 1, [n + 1]], [plan.g, [plan.g, n + 3]]]);
		}
		const { land, lo, hi } = P.res, ids = P.ids, NP = ids.length;
		const fate = new Uint8Array(NP * K), sub = [];
		let nr = 0, no = 0;
		for (let i = 0; i < NP; i++) {
			let cnt = 0;
			for (let k = 0; k < K; k++) {
				const c = i * K + k, o = 4 * c;
				if (bvHit(lo, hi, o, a, b)) { fate[c] = 1; nr++; cnt++; continue; }
				const f = land[o];
				const cands = f >= 0 && mod.get(f);
				if (cands) {
					fate[c] = 2; no++;
					const x = [land[o + 2], land[o + 3]];
					let bd = Infinity;
					for (const g of cands) { const r = cage.segDist(g, x); if (r.d < bd - 1e-9) { bd = r.d; land[o] = g; land[o + 1] = r.t; } }
				}
			}
			tint[ids[i]] = cnt / K;
			if (cnt) sub.push(i);
		}
		// replay invalidated walks with their stored seeds on the new cage
		if (sub.length) {
			if (gpu) {
				const r = runWalks(cage, sub.map(i => V[ids[i]]), K, { seeds: sub.map(i => SEEDS[ids[i]]) });
				sub.forEach((i, j) => {
					for (let k = 0; k < K; k++) {
						const c = i * K + k; if (fate[c] !== 1) continue;
						const o = 4 * c, oj = 4 * (j * K + k);
						for (let q = 0; q < 4; q++) { land[o + q] = r.land[oj + q]; lo[o + q] = r.lo[oj + q]; hi[o + q] = r.hi[oj + q]; }
					}
				});
			} else {
				for (const i of sub) for (let k = 0; k < K; k++) {
					const c = i * K + k; if (fate[c] !== 1) continue;
					const w = walk(cage, V[ids[i]], SEEDS[ids[i]], k), o = 4 * c;
					land.set(w.land ? [w.land.f, w.land.t, w.land.x[0], w.land.x[1]] : [-1, 0, 0, 0], o);
					lo.set(w.kdop.lo, o); hi.set(w.kdop.hi, o);
				}
			}
			// (re-walked walks are not drawn: the red shading of the affected region carries it, less busy)
		}
		cut.prevCage = cage;
		const tot = NP * K;
		cut.sumR += nr / tot; cut.sumO += no / tot;
		showStats(nr / tot, no / tot, `${s}/${N}`);
		tintA = 1;
	}

	/** A few re-walked walks drawn as red spheres from the step where they first met the cut. */
	function spawnFx(P, oldCage, newCage, sub, fate, a, b) {
		const order = sub.slice().sort(() => Math.random() - 0.5);
		let made = 0;
		for (const i of order) {
			if (made >= 3) break;
			for (let k = 0; k < K; k++) {
				if (fate[i * K + k] !== 1) continue;
				const p = V[P.ids[i]], sd = SEEDS[P.ids[i]];
				const i0 = firstHitStep(walk(oldCage, p, sd, k), a, b);
				if (i0 < 0) continue;
				const w = walk(newCage, p, sd, k);
				fx.push({ piece: P, sph: w.spheres.slice(i0, i0 + 24), land: w.land, t: 0 });
				made++; break;
			}
		}
	}

	function showStats(r, o, step) {
		const pct = v => (v < 0.095 ? (100 * v).toFixed(1) : Math.round(100 * v)) + '%';
		sR.set(pct(r)); sO.set(pct(o)); sU.set(pct(Math.max(0, 1 - r - o))); sS.set(step);
	}

	function finishCut() {
		const { plan, N } = cut, P = plan.piece;
		const chord = { a: plan.E, b: plan.X, iv: plan.iv };
		const A = makePiece(plan.loopA, plan.cutA, [...P.chords, chord], P.tr);
		const B = makePiece(plan.loopB, plan.cutB, [...P.chords, chord], P.tr);
		const small = A.area < B.area ? A : B, big = small === A ? B : A;
		// drift direction: chord normal towards the small piece (world frame), a little gravity
		const d = [plan.X[0] - plan.E[0], plan.X[1] - plan.E[1]], dl = Math.hypot(d[0], d[1]);
		let nrm = [-d[1] / dl, d[0] / dl];
		const cs = polyCentroid(small.loop);
		if ((cs[0] - plan.E[0]) * nrm[0] + (cs[1] - plan.E[1]) * nrm[1] < 0) nrm = [-nrm[0], -nrm[1]];
		const ca = Math.cos(P.tr.a), sa = Math.sin(P.tr.a), nw = [ca * nrm[0] - sa * nrm[1], sa * nrm[0] + ca * nrm[1]];
		const push = 0.06 + 0.25 * Math.sqrt(small.area);
		small.anim = { base: { ...P.tr }, c: xf(P.tr, cs), DA: (nw[0] >= 0 ? -1 : 1) * 0.2, DT: [nw[0] * push, nw[1] * push - 0.03], t: 0, dur: DRIFT };
		big.anim = { base: { ...P.tr }, c: xf(P.tr, polyCentroid(big.loop)), DA: 0, DT: [-nw[0] * 0.012, -nw[1] * 0.012], t: 0, dur: 0.7 };
		// keep the drifted piece inside the view
		{
			const an = small.anim;
			const fit = (lo, hi, a, b) => (lo < a ? a - lo : hi > b ? b - hi : 0);
			const clampIn = () => {
				an.t = an.dur; const trF = curTr(small); an.t = 0;
				const q = small.loop.map(p => xf(trF, p)), xs = q.map(p => p[0]), ys = q.map(p => p[1]);
				an.DT[0] += fit(Math.min(...xs), Math.max(...xs), -0.06, 1.06);
				an.DT[1] += fit(Math.min(...ys), Math.max(...ys), -0.08, 1.06);
			};
			clampIn();
			// pushed against the frame: slide sideways along the cut instead, away from the shape's middle
			const lost = push - Math.hypot(an.DT[0], an.DT[1] + 0.03);
			if (lost > 0.02) {
				const dw = [ca * d[0] / dl - sa * d[1] / dl, sa * d[0] / dl + ca * d[1] / dl];
				const sgn = (an.c[0] - 0.5) * dw[0] + (an.c[1] - 0.5) * dw[1] >= 0 ? 1 : -1;
				an.DT[0] += sgn * dw[0] * lost; an.DT[1] += sgn * dw[1] * lost;
				clampIn();
			}
		}
		if (reducedMotion) for (const Q of [small, big]) { Q.anim.t = Q.anim.dur; Q.tr = curTr(Q); Q.anim = null; }
		pieces.splice(pieces.indexOf(P), 1, big, small);
		showStats(cut.sumR / N, cut.sumO / N, 'avg');
		tintPiece = null;
		cut = null;
	}

	// ---------------------------------------------------------------- drawing
	function pathOf(pts) { ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.closePath(); }

	function drawPiece(P) {
		const tr = curTr(P);
		const tv = V.map(p => xf(tr, p)), px = tv.map(p => view.toPx(p));
		const lp = P.loop.map(p => view.toPx(xf(tr, p)));
		pathOf(lp); ctx.fillStyle = C.domain; ctx.fill(); // grey cage interior (paper figures)
		ctx.save();
		pathOf(lp); ctx.clip();
		// flat fill (one path: no seams)
		ctx.fillStyle = C.star; ctx.beginPath();
		for (const [a, b, c] of T) { ctx.moveTo(px[a][0], px[a][1]); ctx.lineTo(px[b][0], px[b][1]); ctx.lineTo(px[c][0], px[c][1]); ctx.closePath(); }
		ctx.fill();
		// re-walk tint of the last step, bucketed (few paths: no seams inside a bucket)
		if (P === tintPiece && tintA > 0.01) {
			const buckets = [[], [], [], []];
			for (const t of T) {
				const v = (tint[t[0]] + tint[t[1]] + tint[t[2]]) / 3;
				if (v > 0.004) buckets[Math.min(3, Math.floor(v * 10))].push(t);
			}
			ctx.fillStyle = C.red;
			buckets.forEach((B, l) => {
				if (!B.length) return;
				ctx.globalAlpha = tintA * (0.24 + 0.16 * l);
				ctx.beginPath();
				for (const [a, b, c] of B) { ctx.moveTo(px[a][0], px[a][1]); ctx.lineTo(px[b][0], px[b][1]); ctx.lineTo(px[c][0], px[c][1]); ctx.closePath(); }
				ctx.fill();
			});
			ctx.globalAlpha = 1;
		}
		// cut faces of the shape (red, the clip keeps the inner half)
		if (P.chords.length) {
			ctx.strokeStyle = C.purple; ctx.lineWidth = 9; ctx.lineCap = 'butt'; ctx.beginPath();
			for (const ch of P.chords) for (const [t0, t1] of ch.iv) {
				const p = view.toPx(xf(tr, lerp2(ch.a, ch.b, t0))), q = view.toPx(xf(tr, lerp2(ch.a, ch.b, t1)));
				ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]);
			}
			ctx.stroke();
		}
		// thick black outline
		ctx.strokeStyle = C.ink; ctx.lineWidth = 2.6; ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.beginPath();
		for (const [a, b] of BND) { ctx.moveTo(px[a][0], px[a][1]); ctx.lineTo(px[b][0], px[b][1]); }
		ctx.stroke();
		ctx.restore();
		// cage: grey, cut edges red
		ctx.lineCap = 'round';
		const m = lp.length;
		for (const purple of [false, true]) {
			ctx.strokeStyle = purple ? C.purple : C.cage; ctx.lineWidth = purple ? 2.6 : 2.2; ctx.beginPath();
			for (let i = 0; i < m; i++) if (!!P.cutE[i] === purple) { const p = lp[i], q = lp[(i + 1) % m]; ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); }
			ctx.stroke();
		}
		ctx.fillStyle = C.cage;
		for (const p of lp) { ctx.beginPath(); ctx.arc(p[0], p[1], 2.9, 0, 7); ctx.fill(); }
	}

	function drawKnife() {
		const { plan } = cut, P = plan.piece, tr = curTr(P), u = cut.tipU;
		const E = view.toPx(xf(tr, plan.E)), tip = view.toPx(xf(tr, lerp2(plan.E, plan.X, u)));
		// cut through the shape so far
		ctx.save(); pathOf(P.loop.map(p => view.toPx(xf(tr, p)))); ctx.clip();
		ctx.strokeStyle = C.purple; ctx.lineWidth = 5; ctx.lineCap = 'round'; ctx.beginPath();
		for (const [t0, t1] of plan.iv) {
			if (t0 >= u) break;
			const p = view.toPx(xf(tr, lerp2(plan.E, plan.X, t0))), q = view.toPx(xf(tr, lerp2(plan.E, plan.X, Math.min(t1, u))));
			ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]);
		}
		ctx.stroke(); ctx.restore();
		// slit in the cage
		ctx.strokeStyle = C.purple; ctx.lineWidth = 2.6; ctx.beginPath(); ctx.moveTo(E[0], E[1]); ctx.lineTo(tip[0], tip[1]); ctx.stroke();
		ctx.fillStyle = C.purple; ctx.beginPath(); ctx.arc(E[0], E[1], 3.4, 0, 7); ctx.fill();
		// knife tip
		ctx.save(); ctx.shadowColor = 'rgba(255,0,0,.45)'; ctx.shadowBlur = 10;
		ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(tip[0], tip[1], 6.5, 0, 7); ctx.fill(); ctx.restore();
		ctx.fillStyle = C.purple; ctx.beginPath(); ctx.arc(tip[0], tip[1], 4.2, 0, 7); ctx.fill();
	}

	function drawFx() {
		for (const e of fx) {
			const tr = curTr(e.piece), life = 1 - clamp01((e.t - 0.75) / 0.45);
			const pts = [];
			e.sph.forEach((s, i) => {
				const g = easeOut(clamp01((e.t - i * 0.035) / 0.25));
				if (g <= 0) return;
				const c = xf(tr, s.c); pts.push(c);
				drawSphere(ctx, view, c, s.r * g, sprites.red, { alpha: 0.38 * life });
			});
			if (pts.length > 1) {
				ctx.globalAlpha = 0.8 * life; ctx.strokeStyle = C.red; ctx.lineWidth = 1.2; ctx.beginPath();
				pts.forEach((c, i) => { const p = view.toPx(c); i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
				ctx.stroke(); ctx.globalAlpha = 1;
			}
		}
	}

	function drawTrail() {
		if (!trail || trail.alpha <= 0.01) return;
		const a = view.toPx(trail.a), b = view.toPx(trail.b);
		ctx.save(); ctx.globalAlpha = trail.alpha;
		ctx.strokeStyle = C.ink; ctx.lineWidth = 1.6; ctx.setLineDash([6, 6]); ctx.lineCap = 'round';
		ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); ctx.setLineDash([]);
		ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(a[0], a[1], 3, 0, 7); ctx.fill();
		if (trail.finger) { ctx.globalAlpha = trail.alpha * 0.3; ctx.beginPath(); ctx.arc(b[0], b[1], 13, 0, 7); ctx.fill(); }
		ctx.restore();
	}

	function draw() {
		begin(ctx, stage);
		for (const P of pieces) drawPiece(P);
		if (cut) drawKnife();
		drawFx();
		drawTrail();
	}

	// ---------------------------------------------------------------- loop (runs only while something moves)
	let started = false, raf = 0, lastTs = 0, dragging = false;
	const active = () => !!(cut || demo || fx.length || tintA > 0.01 || pieces.some(P => P.anim) || (trail && !dragging && trail.alpha > 0.01));
	function kick() { if (started && !raf) raf = requestAnimationFrame(frame); }
	function frame(ts) {
		raf = 0;
		const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 1 / 60;
		lastTs = ts;
		update(dt);
		draw();
		if (active() || dragging) kick(); else lastTs = 0;
	}
	function update(dt) {
		if (demo) {
			demo.t += dt;
			const k = (demo.t - demo.wait) / 0.75;
			if (k >= 0) {
				trail = { a: DEMO.A, b: lerp2(DEMO.A, DEMO.B, ease(clamp01(k))), alpha: 0.75, finger: true };
				if (k >= 1) { demo = null; trail.finger = false; tryCut(DEMO.A, DEMO.B); }
			}
		}
		if (trail && !dragging && !demo) trail.alpha = Math.max(0, trail.alpha - dt * 1.6);
		if (cut) {
			cut.t += dt;
			if (cut.phase === 'move') {
				cut.tipU = (cut.s + ease(clamp01(cut.t / MOVE))) / cut.N;
				if (cut.t >= MOVE) {
					cut.s++; cut.tipU = cut.s / cut.N;
					doStep(cut.s);
					if (cut.s === cut.N) finishCut();
					else { cut.phase = 'pause'; cut.t = 0; }
				}
			} else if (cut.t >= PAUSE) { cut.phase = 'move'; cut.t = 0; }
		}
		for (const P of pieces) if (P.anim) { P.anim.t += dt; if (P.anim.t >= P.anim.dur) { P.tr = curTr(P); P.anim = null; } }
		for (const e of fx) e.t += dt;
		fx = fx.filter(e => e.t < 1.2);
		if (!cut) tintA = Math.max(0, tintA - dt * 0.9);
	}

	// ---------------------------------------------------------------- input
	let A0 = null;
	const detach = onPointer(stage.canvases.ink, view, {
		down(p) {
			demo = null;
			if (cut) return;
			dragging = true; A0 = p; trail = { a: p, b: p, alpha: 0.75 };
			kick();
		},
		move(p) { if (!dragging) return; trail.b = p; kick(); },
		up(p) {
			if (!dragging) return;
			dragging = false; trail.b = p;
			tryCut(A0, p);
			kick(); if (!started) draw();
		},
	});

	function reset() {
		cut = null; demo = null; fx = []; trail = null; tintA = 0; tintPiece = null;
		first.res = { land: res0.land.slice(), lo: res0.lo.slice(), hi: res0.hi.slice() };
		pieces = [first];
		['–', '–', '–', '–'].forEach((t, i) => [sR, sO, sU, sS][i].set(t));
		hintUI.set('Swipe across an arm'); hintUI.el.classList.remove('gone');
		draw();
	}

	stage.onResize(() => draw());
	draw();
	let demoDone = false;

	return {
		start() {
			started = true;
			if (!demoDone && !reducedMotion) { demoDone = true; demo = { wait: 0.9, t: 0 }; }
			draw(); kick();
		},
		stop() { started = false; cancelAnimationFrame(raf); raf = 0; lastTs = 0; },
		destroy() { this.stop(); clearTimeout(hintTimer); detach(); root.replaceChildren(); },
	};
}

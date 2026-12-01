// m3-reuse: "A cut invalidates only a few walks".
// Every mesh vertex of the starfish stores K walks (GPU). A slit cut advances in steps; each step tests ONLY the
// new piece of the cut (old tip -> new tip) against each walk's 8-DOP: hit = re-walk (same seed, new cage),
// landed on a modified segment = on-face update, otherwise the walk is reused as is.
import { Cage2D, KDOP8_AXES, walk, slitCage, onFaceUpdate, pointSeed, firstHitStep, makeRng } from '../core/wos2d.js';
import { runWalks, gpuAvailable } from '../core/gpu-wos.js';
import {
	C, reducedMotion, loadJSON, loadSprites, h, makeStage, makeView, begin, drawDomain, drawCage, drawSphere,
	meshBoundary, drawMesh, onPointer, makeLoop, controls, button, stat, hint,
} from '../core/ui.js';
import { planCut, cutAt, drawCut, drawPlan, ease } from './m3-knife.js';

const NAME = 'm3-reuse';
const NSTEPS = 8;
const DEFAULT_DRAG = [[0.30, 0.74], [0.50, 0.74]]; // across the top arm, entering from the left
const BATCH = 40;                                  // points per GPU replay batch (one batch per frame)
const INFLATE = 4e-6;
const MAX_R = 0.085;                               // sampled walks drawn: no sphere larger than this                              // float32 safety margin of the BV test (CUT_INFLATE)
const FATE_COL = [C.blue, C.red, C.amber];

const CSS = `
.m-${NAME} .m3-grid { display: grid; grid-template-columns: minmax(0, 1fr) 210px; gap: 8px 26px; align-items: center; }
.m-${NAME} .m3-side { display: flex; flex-direction: column; align-items: center; gap: 16px; }
.m-${NAME} .m3-stats { display: flex; flex-direction: column; gap: 12px; }
.m-${NAME} .m3-stats .stat b { font-size: 34px; }
.m-${NAME} .m3-spark { display: flex; flex-direction: column; align-items: center; gap: 2px; }
.m-${NAME} .m3-spark canvas { width: 200px; height: 84px; display: block; }
.m-${NAME} .m3-cap { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: .05em; text-align: center; }
.m-${NAME} .m3-count { font: 700 13px/1 var(--font); color: var(--muted); font-variant-numeric: tabular-nums; min-width: 34px; text-align: center; }
@media (max-width: 720px) {
	.m-${NAME} .m3-grid { grid-template-columns: 1fr; }
	.m-${NAME} .m3-side { flex-direction: row; flex-wrap: wrap; justify-content: center; gap: 10px 18px; }
	.m-${NAME} .m3-stats { flex-direction: row; gap: 14px; }
	.m-${NAME} .m3-stats .stat b { font-size: 24px; }
	.m-${NAME} .m3-stats .stat { min-width: 64px; }
}`;

function injectCSS() {
	if (document.querySelector(`style[data-mod="${NAME}"]`)) return;
	document.head.append(h('style', { 'data-mod': NAME }, CSS));
}

/** bvHitsSegment for 8-DOP intervals stored flat (lo/hi[o..o+3] on KDOP8_AXES). */
function kdopHits(lo, hi, o, a, b) {
	for (let k = 0; k < 4; k++) {
		const ax = KDOP8_AXES[k];
		const qa = ax[0] * a[0] + ax[1] * a[1], qb = ax[0] * b[0] + ax[1] * b[1];
		if (hi[o + k] < Math.min(qa, qb) - INFLATE || lo[o + k] > Math.max(qa, qb) + INFLATE) return false;
	}
	let nx = b[1] - a[1], ny = -(b[0] - a[0]);
	const ln = Math.hypot(nx, ny);
	if (ln < 1e-30) return true;
	nx /= ln; ny /= ln;
	const off = nx * a[0] + ny * a[1];
	const cen = nx * 0.5 * (lo[o] + hi[o]) + ny * 0.5 * (lo[o + 1] + hi[o + 1]);
	const rad = Math.abs(nx) * 0.5 * (hi[o] - lo[o]) + Math.abs(ny) * 0.5 * (hi[o + 1] - lo[o + 1]);
	return !(cen - rad > off + INFLATE || cen + rad < off - INFLATE);
}

function segPointDist(p, a, b) {
	const ex = b[0] - a[0], ey = b[1] - a[1], ee = ex * ex + ey * ey;
	const t = ee > 0 ? Math.min(1, Math.max(0, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / ee)) : 0;
	return Math.hypot(p[0] - a[0] - t * ex, p[1] - a[1] - t * ey);
}

export async function mount(root) {
	injectCSS();
	root.classList.add(`m-${NAME}`);
	const [D, sprites] = await Promise.all([loadJSON('assets/data/star2d.json'), loadSprites()]);
	const base = Cage2D.fromLoops(D.loops);
	const nBase = base.segs.length;
	// query points: interior mesh vertices (outline vertices would draw a dotted line of pies over the silhouette)
	const pts = D.verts.slice(D.outline.length).map(v => [v[0], v[1]]);
	const tris = D.tris, boundary = meshBoundary(tris);
	const P = pts.length;
	const K = gpuAvailable() ? 256 : 32;
	const NW = P * K;
	const seeds = pts.map((_, i) => pointSeed(7, i));

	// ---- DOM
	const grid = h('div', { class: 'm3-grid' });
	root.append(grid);
	const left = h('div', {});
	grid.append(left);
	const stage = makeStage(left, { aspect: 1, names: ['ink'], maxHeight: '70vh' });
	const view = makeView(stage, [0.03, 0.03, 0.97, 0.97], 10);
	const ctx = stage.ctx('ink');
	const side = h('div', { class: 'm3-side' });
	grid.append(side);
	const statsEl = h('div', { class: 'm3-stats' });
	side.append(statsEl);
	const sReuse = stat(statsEl, 'reused', { color: C.blue });
	const sRewalk = stat(statsEl, 're-walked', { color: C.red });
	const sOnface = stat(statsEl, 'on-face', { color: C.amber });
	const spark = h('canvas', {});
	side.append(h('div', { class: 'm3-spark' }, spark, h('div', { class: 'm3-cap' }, '% per cut step')));
	const sctx = spark.getContext('2d');
	const ctl = controls(root);
	const bStep = button(ctl, 'Step', () => { userAct(); playing = false; syncPlay(); doStep(); }, { primary: true });
	const bPlay = button(ctl, 'Play', () => { userAct(); playing = !playing; if (playing && step >= NSTEPS) resetCut(); syncPlay(); });
	button(ctl, 'Reset', () => { userAct(); playing = false; syncPlay(); resetCut(); });
	const count = h('span', { class: 'm3-count' }, '0/' + NSTEPS);
	ctl.append(count);
	ctl.append(h('span', { class: 'm3-cap', style: 'text-transform:none;letter-spacing:0' }, `${P} points × ${K} walks`));
	const hn = hint(stage, 'Drag across an arm to cut');
	hn.el.style.top = 'auto'; hn.el.style.bottom = '8px';

	// ---- state
	const init = runWalks(base, pts, K, { seeds });
	let land, lo, hi;
	const fate = new Uint8Array(NW);
	const ptFate = new Float32Array(P * 3); // per point fractions (reuse, rewalk, onface) of the current step
	let plan = planCut(base, ...DEFAULT_DRAG);
	let step = 0, cage = base, hist = [], samples = [], cur = null; // cur: {a, b} new piece of the current step
	let anim = { t0: -1, dur: 0 };
	let playing = false, lastStepT = 0, touched = false, dirty = true, now = 0, drag = null, started = false, shownStats = false, pending = null;
	const check = { steps: [], mismatch: 0, tieSwaps: 0, verify: false, pts: 0, bad: [] };

	function resetCut() {
		pending = null;
		land = init.land.slice(); lo = init.lo.slice(); hi = init.hi.slice();
		fate.fill(0); ptFate.fill(0);
		step = 0; cage = base; hist = []; samples = []; cur = null; anim = { t0: -1, dur: 0 };
		check.steps = []; check.mismatch = 0; check.tieSwaps = 0; check.bad = [];
		[sReuse, sRewalk, sOnface].forEach(s => s.set('–'));
		count.textContent = '0/' + NSTEPS;
		bStep.disabled = false;
		dirty = true;
	}

	function doStep() {
		if (!plan || step >= NSTEPS) return;
		processPending(true);
		const a = step ? cutAt(plan, plan.len * step / NSTEPS) : plan.E;
		const b = cutAt(plan, plan.len * (step + 1) / NSTEPS);
		const prev = cage;
		const r = slitCage(base, plan.f, plan.alpha, b);
		const lipA = nBase, lipB = nBase + 1, rest = nBase + 2;
		// modified segments: the split entry edge (first step), then the two lips whose tip moved
		const isMod = f => (step === 0 ? f === plan.f : f === lipA || f === lipB);
		// the replay: same seeds on the new cage (a re-walk retraces its old path up to the first invalid sphere)
		let nr = 0, no = 0;
		ptFate.fill(0);
		// 1) check: only the new piece a-b against each stored 8-DOP; on-face update in place
		const hitPts = [];
		for (let i = 0; i < P; i++) {
			let any = false;
			for (let k = 0; k < K; k++) {
				const c = i * K + k, o = 4 * c;
				let fz = 0;
				if (kdopHits(lo, hi, o, a, b)) { fz = 1; nr++; any = true; }
				else if (land[o] >= 0 && isMod(land[o])) {
					fz = 2; no++;
					const f0 = land[o];
					const cand = step === 0 ? [plan.f, rest] : [f0];
					const u = onFaceUpdate(r.cage, { f: f0, x: [land[o + 2], land[o + 3]], t: land[o + 1] }, cand);
					land[o] = u.f; land[o + 1] = u.t;
				}
				fate[c] = fz;
				ptFate[3 * i + fz] += 1 / K;
			}
			if (any || check.verify) hitPts.push(i);
		}
		// 2) re-walk: replay with the stored seeds on the new cage (same path up to the first invalid sphere),
		//    on the GPU, for the points that own a flagged walk; only flagged walks take the new result
		//    (spread over a few frames: one GPU batch of points per frame)
		pending = { cage: r.cage, hitPts, j: 0, mism: 0 };
		step++;
		cage = r.cage; cur = { a, b, prev };
		const st = { reuse: 100 * (NW - nr - no) / NW, rewalk: 100 * nr / NW, onface: 100 * no / NW };
		hist.push(st);
		check.steps.push({ ...st, mismatch: 0, pts: hitPts.length });
		samples = []; // sampled walks are not drawn: the pies carry the story (less busy)
		anim = { t0: now, dur: reducedMotion ? 0 : 1.5 };
		shownStats = false;
		lastStepT = now;
		count.textContent = `${step}/${NSTEPS}`;
		bStep.disabled = step >= NSTEPS;
		if (reducedMotion) showStats();
		dirty = true;
	}
	/** Run the replay for the next batch of points (all of them if all = true). */
	function processPending(all = false) {
		while (pending) {
			const pd = pending, ids = pd.hitPts.slice(pd.j, pd.j + (all ? pd.hitPts.length : BATCH));
			if (ids.length) {
				const res = runWalks(pd.cage, ids.map(i => pts[i]), K, { seeds: ids.map(i => seeds[i]) });
				ids.forEach((i, j) => {
					for (let k = 0; k < K; k++) {
						const o = 4 * (i * K + k), oj = 4 * (j * K + k);
						if (fate[i * K + k] === 1) for (let q = 0; q < 4; q++) { land[o + q] = res.land[oj + q]; lo[o + q] = res.lo[oj + q]; hi[o + q] = res.hi[oj + q]; }
						// sanity: a reused / on-face walk must agree with its replay (same boundary value)
						else if (isLipSwap(land, res.land, o, oj)) check.tieSwaps++;
						else if (!sameValue(pd.cage, land, res.land, o, oj)) { pd.mism++; if (check.bad.length < 12) check.bad.push({ step, i, k, fate: fate[i * K + k], st: Array.from(land.slice(o, o + 4)), re: Array.from(res.land.slice(oj, oj + 4)) }); }
					}
				});
			}
			pd.j += ids.length;
			if (pd.j >= pd.hitPts.length) {
				pending = null;
				check.steps[check.steps.length - 1].mismatch = pd.mism; check.mismatch += pd.mism;
			}
			if (!all) break;
		}
	}
	function showStats() {
		const st = hist[hist.length - 1];
		if (!st) return;
		sReuse.set(st.reuse.toFixed(1) + '%'); sRewalk.set(st.rewalk.toFixed(1) + '%'); sOnface.set(st.onface.toFixed(1) + '%');
	}
	// GPU float32 closest-segment ties between the two coincident slit lips are decided by rounding noise
	// (gpu-wos.js tie window 1e-9): same landing point, other lip. Counted apart from real mismatches.
	function isLipSwap(A, B, o, ob) {
		const lips = f => f === nBase || f === nBase + 1;
		return A[o] !== B[ob] && lips(A[o]) && lips(B[ob]) && Math.abs(A[o + 2] - B[ob + 2]) < 2e-3 && Math.abs(A[o + 3] - B[ob + 3]) < 2e-3;
	}
	function sameValue(cg, A, B, o, ob) {
		if (A[o] < 0 || B[ob] < 0) return A[o] === B[ob];
		if (A[o] === B[ob]) return Math.abs(A[o + 1] - B[ob + 1]) < 2e-3;
		const wa = cg.boundaryValue({ f: A[o], t: A[o + 1] }), wb = cg.boundaryValue({ f: B[ob], t: B[ob + 1] });
		const m = new Map(); wa.forEach(([v, w]) => m.set(v, (m.get(v) || 0) + w)); wb.forEach(([v, w]) => m.set(v, (m.get(v) || 0) - w));
		for (const w of m.values()) if (Math.abs(w) > 2e-3) return false;
		return true;
	}

	/** A handful of walks to draw: true re-walks (replayed on CPU), on-face walks, and reused walks near the cut. */
	function pickSamples(prev, next, a, b) {
		const rng = makeRng(991, step);
		const byFate = [[], [], []];
		for (let i = 0; i < P; i++) {
			// one candidate walk per point and fate (random start index), ranked by distance to the new piece
			const d = segPointDist(pts[i], a, b) + 0.06 * rng.next(), k0 = (rng.next() * K) | 0, seen = [0, 0, 0];
			for (let j = 0; j < K; j++) {
				const k = (k0 + j) % K, fz = fate[i * K + k];
				if (seen[fz] < 2) { seen[fz]++; byFate[fz].push({ i, k, d }); }
			}
		}
		byFate.forEach(l => l.sort((p, q) => p.d - q.d));
		const out = [], usedPts = new Set();
		const take = (list, n, fz, test) => {
			let got = 0, tries = 0;
			for (const s of list) {
				if (got >= n || ++tries > 30) break;
				if (usedPts.has(s.i)) continue;
				const old = walk(prev, pts[s.i], seeds[s.i], s.k);
				if (old.spheres.length > 36 || old.spheres.some(q => q.r > MAX_R)) continue; // keep the figure readable
				const extra = test(old, s);
				if (!extra) continue;
				usedPts.add(s.i); got++;
				out.push({ fz, old, ...extra });
			}
		};
		// re-walks: replay with the walk's own seed on the new cage; it diverges at the first sphere the cut meets
		take(byFate[1], 3, 1, (old, s) => {
			const hh = firstHitStep(old, a, b);
			if (hh < 1) return null; // false positive, or broken at the very first sphere: less telling
			return { h: hh, nw: walk(next, pts[s.i], seeds[s.i], s.k) };
		});
		take(byFate[2], 2, 2, () => ({}));
		take(byFate[0], 1, 0, old => (old.spheres.length >= 3 ? {} : null));
		return out;
	}

	// ---- drawing
	function drawPies(u) {
		const sc = Math.min(1, Math.max(0.6, view.s / 620)); // smaller marks on small screens
		for (let i = 0; i < P; i++) {
			const p = view.toPx(pts[i]);
			const fr = ptFate[3 * i + 1] + ptFate[3 * i + 2];
			if (!cur || fr <= 0) {
				ctx.fillStyle = 'rgba(78,191,191,.6)';
				ctx.beginPath(); ctx.arc(p[0], p[1], 1.9 * sc, 0, 7); ctx.fill();
				continue;
			}
			const R = sc * (1.9 + (6.5 * Math.sqrt(fr)) * u);
			if (fr > 0.02) { ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(p[0], p[1], R + 1.2, 0, 7); ctx.fill(); }
			let ang = -Math.PI / 2;
			for (const fz of [1, 2, 0]) {
				const w = ptFate[3 * i + fz];
				if (w <= 0) continue;
				ctx.fillStyle = FATE_COL[fz];
				ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.arc(p[0], p[1], R, ang, ang + 2 * Math.PI * w); ctx.closePath(); ctx.fill();
				ang += 2 * Math.PI * w;
			}
		}
	}
	function pathSeg(spheres, i0, i1, color, lw, land = null) {
		if (i1 - i0 < 1 && !land) return;
		ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
		ctx.beginPath();
		for (let i = i0; i < i1; i++) { const p = view.toPx(spheres[i].c); i === i0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]); }
		if (land) { const p = view.toPx(land.x); ctx.lineTo(p[0], p[1]); }
		ctx.stroke();
	}
	function drawSamples(u) {
		// u in [0,1]: reveal progress of the sampled walks
		for (const s of samples) {
			const S = s.old.spheres;
			if (s.fz === 1) {
				const hh = s.h, N2 = s.nw.spheres.length;
				const total = hh + 1 + (N2 - hh);
				const shown = u * total;
				for (let i = 0; i < hh && i < shown; i++) drawSphere(ctx, view, S[i].c, S[i].r * ease(Math.min(1, shown - i)), sprites.blue, { alpha: 0.22 });
				pathSeg(S, 0, Math.min(hh + 1, Math.ceil(shown)), C.blue, 1.3);
				if (shown > hh) { // the first invalid sphere: the cut passes through it
					const p = view.toPx(S[hh].c);
					ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = C.red; ctx.lineWidth = 1.6;
					ctx.beginPath(); ctx.arc(p[0], p[1], S[hh].r * view.s, 0, 7); ctx.stroke(); ctx.restore();
				}
				const NS = s.nw.spheres;
				for (let i = hh; i < N2; i++) {
					const g = shown - (i + 1);
					if (g <= 0) break;
					drawSphere(ctx, view, NS[i].c, NS[i].r * ease(Math.min(1, g)), sprites.red, { alpha: 0.36 });
				}
				const done = shown >= total;
				pathSeg(NS, hh, Math.min(N2, Math.max(hh, Math.ceil(shown - 1))), C.red, 1.6, done ? s.nw.land : null);
				if (done && s.nw.land) dot(s.nw.land.x, C.red, 3.4);
			} else {
				const n = S.length, shown = u * n;
				for (let i = 0; i < n && i < shown; i++) drawSphere(ctx, view, S[i].c, S[i].r * ease(Math.min(1, shown - i)), sprites.blue, { alpha: 0.22 });
				const col = s.fz === 2 ? C.amber : C.blue;
				pathSeg(S, 0, Math.min(n, Math.ceil(shown)), col, s.fz === 2 ? 1.6 : 1.3, shown >= n ? s.old.land : null);
				if (shown >= n && s.old.land) dot(s.old.land.x, col, s.fz === 2 ? 4 : 3);
			}
			dot(S[0].c, C.ink, 2.6);
		}
	}
	function dot(x, col, r) {
		const p = view.toPx(x);
		ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(p[0], p[1], r + 1.4, 0, 7); ctx.fill();
		ctx.fillStyle = col; ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, 7); ctx.fill();
	}

	function draw() {
		begin(ctx, stage);
		const t = anim.dur > 0 ? (now - anim.t0) / anim.dur : 1;
		const uKnife = ease(Math.min(1, t / 0.3));
		drawDomain(ctx, view, cur && uKnife < 1 ? cur.prev : cage);
		drawMesh(ctx, view, D.verts, tris, { boundary, lw: 2.6 });
		const uFate = ease(Math.max(0, Math.min(1, (t - 0.3) / 0.25)));
		const uWalk = Math.max(0, Math.min(1, (t - 0.3) / 0.7));
		// cage: show the previous cage until the knife has finished moving
		drawCage(ctx, view, cur && uKnife < 1 ? cur.prev : cage, { lw: 2, dot: 2.6 });
		drawPies(cur ? uFate : 1);
		if (plan) {
			if (step === 0 && !drag) drawPlan(ctx, view, plan);
			else if (cur) {
				const tip = [cur.a[0] + (cur.b[0] - cur.a[0]) * uKnife, cur.a[1] + (cur.b[1] - cur.a[1]) * uKnife];
				// this step's new cut geometry in red; the part cut in earlier steps (the modified faces being grown) in green
				drawCut(ctx, view, plan.E, tip, { from: cur.a, glow: 1, past: C.amber });
				if (step < NSTEPS) {
					// the rest of the planned cut, faint
					const end = view.toPx(cutAt(plan, plan.len)), q = view.toPx(tip);
					ctx.save(); ctx.strokeStyle = C.purple; ctx.globalAlpha = 0.3; ctx.lineWidth = 2; ctx.setLineDash([4, 6]);
					ctx.beginPath(); ctx.moveTo(q[0], q[1]); ctx.lineTo(end[0], end[1]); ctx.stroke(); ctx.restore();
				}
			}
		}
		if (drag) drawPlan(ctx, view, drag.plan, drag.A, drag.B);
		if (t >= 0.3 && cur && !shownStats) { showStats(); shownStats = true; }
		drawSpark();
	}

	function drawSpark() {
		const dpr = stage.dpr, W = 200, H = 84;
		if (spark.width !== W * dpr) { spark.width = W * dpr; spark.height = H * dpr; }
		sctx.setTransform(dpr, 0, 0, dpr, 0, 0); sctx.clearRect(0, 0, W, H);
		const x0 = 8, x1 = W - 8, y0 = H - 14, y1 = 8;
		const ymax = Math.max(10, ...hist.map(s => Math.max(s.rewalk, s.onface))) * 1.15;
		const X = i => x0 + (x1 - x0) * (i + 0.5) / NSTEPS, Y = v => y0 + (y1 - y0) * v / ymax;
		sctx.strokeStyle = C.line; sctx.lineWidth = 1;
		sctx.beginPath(); sctx.moveTo(x0, y0 + 0.5); sctx.lineTo(x1, y0 + 0.5); sctx.stroke();
		sctx.fillStyle = '#9a9a9a'; sctx.font = '600 10px Figtree, system-ui, sans-serif'; sctx.textAlign = 'center';
		for (let i = 0; i < NSTEPS; i++) sctx.fillText(String(i + 1), X(i), H - 2);
		sctx.textAlign = 'left'; sctx.fillText(Math.round(ymax) + '%', 0, 8);
		for (const [key, col] of [['onface', C.amber], ['rewalk', C.red]]) {
			if (!hist.length) continue;
			sctx.strokeStyle = col; sctx.lineWidth = 2; sctx.lineJoin = 'round';
			sctx.beginPath(); hist.forEach((s, i) => (i ? sctx.lineTo(X(i), Y(s[key])) : sctx.moveTo(X(i), Y(s[key])))); sctx.stroke();
			hist.forEach((s, i) => {
				sctx.fillStyle = col; sctx.beginPath(); sctx.arc(X(i), Y(s[key]), i === hist.length - 1 ? 3.6 : 2.2, 0, 7); sctx.fill();
			});
		}
	}

	// ---- interaction: drag to aim the knife
	onPointer(stage.canvases.ink, view, {
		down(p) { userAct(); drag = { A: p, B: p, plan: null }; dirty = true; },
		move(p) { if (!drag) return; drag.B = p; drag.plan = Math.hypot(p[0] - drag.A[0], p[1] - drag.A[1]) > 0.02 ? planCut(base, drag.A, p) : null; dirty = true; },
		up() {
			const pl = drag?.plan; drag = null; dirty = true;
			if (!pl) return;
			plan = pl; resetCut();
			if (!reducedMotion) { playing = true; lastStepT = now - 1; }
			syncPlay();
		},
	});
	function userAct() { if (!touched) { touched = true; hn.hide(); } }
	function syncPlay() { bPlay.textContent = playing ? 'Pause' : 'Play'; ensureLoop(); }

	const loop = makeLoop((dt, t) => {
		now = t;
		if (pending) processPending();
		const animating = anim.dur > 0 && now - anim.t0 < anim.dur + 0.05;
		if (playing && !animating && !drag) {
			if (step >= NSTEPS) { playing = false; syncPlay(); }
			else if (now - lastStepT > (reducedMotion ? 1.0 : anim.dur + 0.35)) doStep();
		}
		if (animating || dirty) { draw(); dirty = false; }
	});
	let running = false;
	function ensureLoop() { if (running) loop.start(); }
	stage.onResize(() => { dirty = true; if (!running) draw(); });

	resetCut();
	draw();
	return {
		start() {
			running = true; loop.start();
			if (!started) { started = true; if (!reducedMotion) { playing = true; lastStepT = performance.now() / 1000 + 0.6; syncPlay(); } }
		},
		stop() { running = false; loop.stop(); },
		destroy() { running = false; loop.stop(); root.replaceChildren(); },
		_debug: { draw, doStep, flush: () => processPending(true), aim(A, B) { plan = planCut(base, A, B); resetCut(); return plan; }, get step() { return step; }, check },
	};
}

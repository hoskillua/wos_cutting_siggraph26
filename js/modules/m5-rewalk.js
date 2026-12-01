// m5-rewalk: "resume, don't restart". One stored walk, then a cut breaks it. Left (ours): replay with the stored seed
// up to the first broken sphere and resume there (unbiased, identical to a full recompute). Right: restart from the
// origin (biased). Then the aggregate (Fig. 5): landings of the invalidated walks crowd the cut on the left and drift
// away from it on the right. Stats: weight of the cut-tip vertex from 16k GPU walks.
import { Cage2D, walk, slitCage, onFaceUpdate, pointSeed, firstHitStep, KDOP8_AXES } from '../core/wos2d.js';
import { runWalks, gpuAvailable } from '../core/gpu-wos.js';
import { C, reducedMotion, loadJSON, h, makeStage, makeView, begin, drawDomain, drawCage, drawSphere, onPointer, makeLoop, controls, button, stat, hint } from '../core/ui.js';
import { planCut, cutAt, drawCut, ease } from './m3-knife.js';

const NAME = 'm5-rewalk';
const DEFAULT_DRAG = [[0.30, 0.74], [0.50, 0.74]];
const DEFAULT_P = [0.505, 0.645];
const INFLATE = 4e-6;
const TG = 0.2;          // seconds for a sphere to grow
const N_AGG = 250;       // aggregate landing dots per panel
const GREY = '#9a9a9a';

const CSS = `
.m-${NAME} .m5-panels { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 22px; }
.m-${NAME} .panel-title.ours { color: ${C.blue}; }
.m-${NAME} .panel-title.restart { color: ${C.red}; }
.m-${NAME} .m5-stats { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px 44px; margin-top: 16px; }
.m-${NAME} .stage canvas.layer-ink { cursor: default; }
@media (max-width: 640px) {
	.m-${NAME} .m5-panels { gap: 6px 10px; }
	.m-${NAME} .m5-stats { gap: 8px 18px; }
	.m-${NAME} .m5-stats .stat { min-width: 0; }
	.m-${NAME} .m5-stats .stat b { font-size: 20px; }
	.m-${NAME} .m5-stats .stat span { font-size: 10.5px; }
}
@media (max-width: 520px) {
	.m-${NAME} .m5-panels { grid-template-columns: 1fr; gap: 12px; max-width: 300px; margin: 0 auto; }
}`;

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

export async function mount(root) {
	if (!document.querySelector(`style[data-mod="${NAME}"]`)) document.head.append(h('style', { 'data-mod': NAME }, CSS));
	root.classList.add(`m-${NAME}`);
	const D = await loadJSON('assets/data/star2d.json');
	const base = Cage2D.fromLoops(D.loops);
	const nBase = base.segs.length;
	const gpu = gpuAvailable();
	const COPIES = gpu ? 16 : 4, K = gpu ? 1024 : 256;

	// ---- DOM: two panels, one row of stats, one button
	const panels = h('div', { class: 'm5-panels' });
	root.append(panels);
	const mk = (title, cls) => {
		const p = h('div', {}, h('div', { class: 'panel-title ' + cls }, title));
		panels.append(p);
		const st = makeStage(p, { aspect: 1, names: ['ink'], maxHeight: '62vh' });
		return { st, view: makeView(st, [0.03, 0.03, 0.97, 0.97], 6), ctx: st.ctx('ink'), side: cls };
	};
	const L = mk('Resume (ours)', 'ours'), R = mk('Restart', 'restart');
	const statsEl = h('div', { class: 'm5-stats' });
	root.append(statsEl);
	const sOurs = stat(statsEl, 'resume', { color: C.blue });
	const sFull = stat(statsEl, 'full recompute', { color: C.ink });
	const sRest = stat(statsEl, 'restart', { color: C.red });
	button(controls(root), 'Next walk', () => { userAct(); nextWalk(); });
	const hn = hint(L.st, 'Drag the point');
	hn.el.style.top = 'auto'; hn.el.style.bottom = '6px';

	// ---- scenario: the default cut, its tip vertex
	const plan = planCut(base, ...DEFAULT_DRAG);
	const TIP = cutAt(plan, plan.len);
	const cutRes = slitCage(base, plan.f, plan.alpha, TIP), cutCage = cutRes.cage;
	const tipV = cutRes.verts.T;
	let p = DEFAULT_P.slice();
	let ks = [], ki = 0, cur = null, tm = null, est = null, vals = null;
	let t0 = 0, stale = false, drag = false, touched = false, running = false, dirty = true, active = true;
	const seedsS = Array.from({ length: COPIES }, (_, j) => pointSeed(5, j));
	const seedsF = Array.from({ length: COPIES }, (_, j) => pointSeed(77, j)); // fresh seeds for restarts
	const valid = w => base.contains(w) && cutCage.contains(w) && base.closest(w).d > 0.004 && cutCage.closest(w).d > 0.004;

	/** Walks from p (stored seed) whose path the cut breaks a few spheres in, short enough to watch; and the view box. */
	function findWalks() {
		const good = [], ok = [];
		for (let k = 0; k < 400 && good.length < 8; k++) {
			const old = walk(base, p, seedsS[0], k);
			if (old.spheres.length > 40) continue;
			const hh = firstHitStep(old, plan.E, TIP);
			if (hh < 0) continue;
			const w = { k, old, h: hh, nw: walk(cutCage, p, seedsS[0], k), rs: walk(cutCage, p, seedsF[0], k) };
			if (!w.nw.land || !w.rs.land) continue;
			(hh >= 2 && hh < old.spheres.length - 1 && w.nw.spheres.length - hh <= 40 && w.rs.spheres.length <= 40 ? good : ok).push(w);
		}
		ks = good.length ? good : ok.length ? ok : [{ k: 0, h: 0, old: walk(base, p, seedsS[0], 0), nw: walk(cutCage, p, seedsS[0], 0), rs: walk(cutCage, p, seedsF[0], 0) }];
		ki = 0;
		// one zoomed view for all of them (stable under "Next walk"): point, cut and every sphere
		let x0 = Math.min(p[0], plan.E[0], TIP[0]), y0 = Math.min(p[1], plan.E[1], TIP[1]), x1 = Math.max(p[0], plan.E[0], TIP[0]), y1 = Math.max(p[1], plan.E[1], TIP[1]);
		for (const w of ks) for (const W of [w.old, w.nw, w.rs]) for (const { c, r } of W.spheres) {
			x0 = Math.min(x0, c[0] - r); y0 = Math.min(y0, c[1] - r); x1 = Math.max(x1, c[0] + r); y1 = Math.max(y1, c[1] + r);
		}
		const side = Math.min(0.94, Math.max(0.5, x1 - x0 + 0.06, y1 - y0 + 0.06));
		const cx = Math.min(0.97 - side / 2, Math.max(0.03 + side / 2, (x0 + x1) / 2)), cy = Math.min(0.97 - side / 2, Math.max(0.03 + side / 2, (y0 + y1) / 2));
		boxTarget = [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2];
		if (!box) box = boxTarget.slice();
		loadWalk();
	}
	/** The story's timeline (seconds from its start), identical in both panels. */
	function loadWalk() {
		cur = ks[ki % ks.length];
		const nO = cur.old.spheres.length, nR = cur.nw.spheres.length - cur.h, nF = cur.rs.spheres.length;
		const dtA = Math.min(0.1, 3 / nO), dtC = Math.min(0.1, 3 / Math.max(nR, nF));
		const tLandA = (nO - 1) * dtA + TG, tB = tLandA + 0.5, tHit = tB + 0.4, tC = tHit + 0.7, tW = tC + 0.4;
		const tD = tW + (Math.max(nR, nF) - 1) * dtC + TG + 0.6;
		tm = { dtA, dtC, tLandA, tB, tHit, tC, tW, tD, end: tD + 1.4 };
	}
	let box = null, boxTarget = null, lastNow = 0;
	function easeBox(now) {
		const dt = Math.min(0.05, Math.max(0, now - lastNow)); lastNow = now;
		const a = reducedMotion ? 1 : 1 - Math.exp(-dt * 7);
		let moving = false;
		for (let i = 0; i < 4; i++) { box[i] += (boxTarget[i] - box[i]) * a; if (Math.abs(boxTarget[i] - box[i]) > 1e-4) moving = true; else box[i] = boxTarget[i]; }
		for (const g of [L, R]) { g.view.box = box.slice(); g.view.fit(); }
		return moving;
	}
	function nextWalk() { ki = (ki + 1) % ks.length; loadWalk(); t0 = performance.now() / 1000; kick(); }

	// ---- the experiment (GPU, 16k walks): stored walks, replays with the same seeds, fresh walks
	function computeEstimates() {
		const rest = nBase + 2, P = seedsS.map(() => p);
		const old = runWalks(base, P, K, { seeds: seedsS });
		const full = runWalks(cutCage, P, K, { seeds: seedsS });      // = replay of every walk with its own seed
		const fresh = runWalks(cutCage, P, K, { seeds: seedsF });     // fresh walks from the origin
		const N = COPIES * K;
		const ours = new Float32Array(2 * N), restart = new Float32Array(2 * N), fullL = new Float32Array(2 * N);
		const inv = [];
		for (let c = 0; c < N; c++) {
			const o = 4 * c;
			fullL[2 * c] = full.land[o]; fullL[2 * c + 1] = full.land[o + 1];
			if (kdopHits(old.lo, old.hi, o, plan.E, TIP)) { // invalid: ours replays (same seed), restart starts afresh
				inv.push(c);
				ours[2 * c] = full.land[o]; ours[2 * c + 1] = full.land[o + 1];
				restart[2 * c] = fresh.land[o]; restart[2 * c + 1] = fresh.land[o + 1];
				continue;
			}
			let f = old.land[o], t = old.land[o + 1];
			if (f === plan.f) { const u = onFaceUpdate(cutCage, { f, x: [old.land[o + 2], old.land[o + 3]], t }, [plan.f, rest]); f = u.f; t = u.t; }
			ours[2 * c] = restart[2 * c] = f; ours[2 * c + 1] = restart[2 * c + 1] = t;
		}
		// aggregate: landings (f, x, y) of N_AGG invalidated walks, replayed (left) and restarted (right)
		const pick = (land) => {
			const out = [], step = Math.max(1, inv.length / N_AGG);
			for (let i = 0; i < inv.length && out.length < N_AGG; i = Math.floor(i + step)) {
				const o = 4 * inv[Math.floor(i)];
				if (land[o] >= 0) out.push({ f: land[o], x: [land[o + 2], land[o + 3]] });
			}
			return out;
		};
		est = { full: fullL, ours, restart, inv: inv.length / N, N, aggL: pick(full.land), aggR: pick(fresh.land), nBase };
		const ms = (A, v) => {
			let s = 0, m = 0;
			for (let c = 0; c < A.length / 2; c++) {
				const f = A[2 * c]; if (f < 0) continue;
				const sg = cutCage.segs[f], t = A[2 * c + 1];
				s += (sg[0] === v ? 1 - t : 0) + (sg[1] === v ? t : 0); m++;
			}
			return { mu: s / Math.max(1, m) };
		};
		vals = { full: ms(fullL, tipV), ours: ms(ours, tipV), restart: ms(restart, tipV) };
		sOurs.set(vals.ours.mu.toFixed(3)); sFull.set(vals.full.mu.toFixed(3)); sRest.set(vals.restart.mu.toFixed(3));
	}

	// ---- drawing
	const poly = (ctx, view, pts, col, alpha, { lw = 1.1, dash = null } = {}) => {
		if (alpha <= 0.002 || pts.length < 2) return;
		ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.lineJoin = ctx.lineCap = 'round';
		if (dash) ctx.setLineDash(dash);
		ctx.beginPath(); pts.forEach((x, i) => { const q = view.toPx(x); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }); ctx.stroke();
		ctx.restore();
	};
	const landDot = (ctx, view, x, alpha, r = 4.2, lwo = 1.2, ao = 1) => {
		if (alpha <= 0.002) return;
		const q = view.toPx(x);
		ctx.save(); ctx.globalAlpha = alpha; ctx.fillStyle = C.land; ctx.beginPath(); ctx.arc(q[0], q[1], r, 0, 7); ctx.fill();
		ctx.globalAlpha = alpha * ao; ctx.strokeStyle = C.ink; ctx.lineWidth = lwo; ctx.stroke(); ctx.restore();
	};
	/** A walk growing sphere by sphere from time ts with step dt; path from `from` (optional) through the centres. */
	function seq(g, S, land, ts, dt, style, pathCol, tau, alpha, from = null) {
		const { ctx, view } = g;
		const pts = from ? [from] : [];
		let last = -1;
		for (let i = 0; i < S.length; i++) {
			const u = (tau - ts - i * dt) / TG;
			if (u <= 0) break;
			drawSphere(ctx, view, S[i].c, S[i].r * ease(u), style, { alpha: 0.42 * alpha });
			pts.push(S[i].c); last = i;
		}
		const tl = ts + (S.length - 1) * dt + TG;
		if (last === S.length - 1 && tau > tl && land) pts.push(land.x);
		poly(ctx, view, pts, pathCol, alpha);
		if (land) landDot(ctx, view, land.x, alpha * ease((tau - tl) / 0.2));
	}

	function drawPanel(g, tau) {
		const { ctx, view, st, side } = g, T = tm, S = cur.old.spheres, hh = Math.max(0, cur.h);
		begin(ctx, st);
		const cutU = ease((tau - T.tB) / 0.4), cg = cutU >= 1 ? cutCage : base;
		drawDomain(ctx, view, cg);
		drawCage(ctx, view, cg, { lw: 2, dot: 2.6 });
		const dim = 1 - 0.45 * ease((tau - T.tD) / 0.3);  // the hero walk steps back under the aggregate
		const fC = ease((tau - T.tC) / 0.4);              // C: the invalid part fades
		const hit = tau > T.tHit;
		// A/B: the cached walk (left keeps spheres before the broken one; right drops it all)
		const pts = [];
		for (let i = 0; i < S.length; i++) {
			const u = (tau - i * T.dtA) / TG;
			if (u <= 0) break;
			const keep = side === 'ours' && i < hh;
			const a = (keep ? 1 : 1 - fC) * dim;
			const st2 = hit && i === hh ? 'hit' : 'walk';
			if (a > 0.002) drawSphere(ctx, view, S[i].c, S[i].r * ease(u), st2, { alpha: 0.42 * a, lw: st2 === 'hit' ? 1.8 : 1.2 });
			pts.push(S[i].c);
		}
		const oldDone = tau > T.tLandA;
		if (side === 'ours') {
			poly(ctx, view, pts.slice(0, hh + 1), C.ink, dim);
			poly(ctx, view, pts.slice(hh).concat(oldDone ? [cur.old.land.x] : []), C.ink, (1 - fC) * dim);
		} else {
			const all = pts.concat(oldDone ? [cur.old.land.x] : []);
			poly(ctx, view, all, C.ink, (1 - fC) * dim);
			poly(ctx, view, all, GREY, 0.5 * fC * dim, { lw: 1.2, dash: [3, 4] });
		}
		landDot(ctx, view, cur.old.land.x, ease((tau - T.tLandA) / 0.2) * (1 - ease((tau - T.tHit) / 0.4)));
		// B: pulse on the first broken sphere
		if (hit && tau < T.tHit + 0.6 && S[hh]) {
			const u = (tau - T.tHit) / 0.6, q = view.toPx(S[hh].c);
			ctx.save(); ctx.globalAlpha = 1 - u; ctx.strokeStyle = C.red; ctx.lineWidth = 2.2;
			ctx.beginPath(); ctx.arc(q[0], q[1], S[hh].r * view.s * (1 + 0.35 * ease(u)), 0, 7); ctx.stroke(); ctx.restore();
		}
		// C: resume from the broken sphere's centre (left) / a fresh walk from the origin (right)
		if (tau > T.tW) {
			if (side === 'ours') seq(g, cur.nw.spheres.slice(hh), cur.nw.land, T.tW, T.dtC, 'resume', C.resumeText, tau, dim);
			else seq(g, cur.rs.spheres, cur.rs.land, T.tW, T.dtC, 'resume', C.resumeText, tau, dim);
		}
		// the cut grows in from the cage edge to the tip; its tip vertex is the weight shown below
		if (cutU > 0) drawCut(ctx, view, plan.E, cutAt(plan, plan.len * cutU));
		const qt = view.toPx(TIP);
		ctx.save(); ctx.globalAlpha = 0.3 + 0.7 * (cutU >= 1 ? 1 : 0);
		ctx.fillStyle = C.ink; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2;
		ctx.beginPath(); ctx.arc(qt[0], qt[1], 5.2, 0, 7); ctx.fill(); ctx.stroke(); ctx.restore();
		// D: landings of the invalidated walks (Fig. 5)
		if (est && !stale && tau > T.tD) {
			const A = side === 'ours' ? est.aggL : est.aggR;
			for (let i = 0; i < A.length; i++) landDot(ctx, view, A[i].x, 0.75 * ease((tau - T.tD - 0.3 - 0.8 * i / A.length) / 0.25), 2.2, 0.7, 0.4 / 0.75);
		}
		// the query point
		const q = view.toPx(p);
		ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(q[0], q[1], 7, 0, 7); ctx.fill();
		ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(q[0], q[1], 4.6, 0, 7); ctx.fill();
	}

	// ---- interaction: drag the point (valid positions only); estimates recomputed on release
	for (const g of [L, R]) {
		const near = w => Math.hypot(w[0] - p[0], w[1] - p[1]) < 20 / g.view.s;
		const cv = g.st.canvases.ink;
		onPointer(cv, g.view, {
			down(w) { if (!near(w)) return; userAct(); drag = true; stale = true; t0 = -1e6; kick(); },
			move(w) { if (drag && valid(w)) { p = w; findWalks(); kick(); } },
			up() {
				if (!drag) return;
				drag = false; computeEstimates(); stale = false;
				t0 = performance.now() / 1000 - tm.tD; // straight to the aggregate for the new point
				kick();
			},
			hover(w) { cv.style.cursor = near(w) ? 'grab' : 'default'; },
		});
	}
	function userAct() { if (!touched) { touched = true; hn.hide(); } }

	// ---- loop: draw only while something moves
	function frame() {
		const now = performance.now() / 1000;
		const tau = reducedMotion ? 1e6 : now - t0;
		const mv = easeBox(now);
		drawPanel(L, tau); drawPanel(R, tau);
		return mv || tau < tm.end;
	}
	const loop = makeLoop(() => {
		if (!active && !dirty) return;
		active = frame() || drag;
		dirty = false;
	});
	function kick() { dirty = true; active = true; if (!running) frame(); }
	[L, R].forEach(g => g.st.onResize(() => { if (box) frame(); }));

	findWalks();
	computeEstimates();
	t0 = -1e6; // static end state until first visible
	frame();

	let first = true;
	return {
		start() {
			running = true;
			if (first) { first = false; if (!reducedMotion) t0 = performance.now() / 1000 + 0.3; }
			kick(); loop.start();
		},
		stop() { running = false; loop.stop(); },
		destroy() { running = false; loop.stop(); root.replaceChildren(); },
		_debug: { get vals() { return vals; }, get est() { return est; }, get cur() { return cur; }, nextWalk },
	};
}

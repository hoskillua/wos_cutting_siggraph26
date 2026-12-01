// m4-bv: "One bounding volume per walk". The same walk and the same cut in two panels: left its axis-aligned box,
// right its 8-DOP. Rotating the cut, the loose box raises false alarms the octagon does not (paper Fig. 4). Under each
// panel: the false-alarm rate over ~3,000 cached walks at this angle, with a sparkline over 0-180 deg (Fig. 13).
import { Cage2D, walk, pointSeed, KDOP8_AXES, bvHitsSegment, sphereHitsSegment } from '../core/wos2d.js';
import { C, reducedMotion, loadJSON, h, makeStage, makeView, begin, drawDomain, drawCage, drawSphere, onPointer, makeLoop, controls, slider, hint } from '../core/ui.js';

const NAME = 'm4-bv';
const NPTS = 115, NWALK = 26;  // ~3000 cached walks from half of the mesh vertices
const NANG = 73;               // sparkline samples over [0, 180) degrees (2.5 deg apart; smoothed circularly, period 180)
const L = 0.26;                // cut length (world units)
const GREY = '#a3a3a3';
const SPW = 120, SPH = 34;     // sparkline CSS size
const ease = t => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
const DEG = Math.PI / 180;

const CSS = `
.m-${NAME} .m4-panels { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 18px; max-width: 780px; margin: 0 auto; }
.m-${NAME} .m4-panel { min-width: 0; display: flex; flex-direction: column; align-items: center; }
.m-${NAME} .m4-panel .stage { width: 100%; }
.m-${NAME} .m4-verdict { position: absolute; left: 8px; top: 8px; background: #fff; border-radius: 999px; padding: 3px 10px;
	font-size: 13px; font-weight: 700; line-height: 1.3; pointer-events: none; box-shadow: 0 1px 3px rgba(0,0,0,.12); white-space: nowrap; }
.m-${NAME} .m4-num { margin-top: 10px; display: flex; flex-direction: column; align-items: center; }
.m-${NAME} .m4-num b { font-size: 28px; line-height: 1.05; font-weight: 800; font-variant-numeric: tabular-nums; color: ${C.ink}; }
.m-${NAME} .m4-num span { font-size: 12px; color: ${C.muted}; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; }
.m-${NAME} .m4-num canvas { width: ${SPW}px; height: ${SPH}px; display: block; margin-top: 6px; }
.m-${NAME} .hint { top: auto; bottom: 8px; }
@media (max-width: 560px) {
	.m-${NAME} .m4-panels { gap: 8px 12px; }
	.m-${NAME} .m4-verdict { left: 5px; top: 5px; font-size: 12px; padding: 2px 8px; }
	.m-${NAME} .m4-num b { font-size: 22px; }
	.m-${NAME} .m4-num span { font-size: 10.5px; }
	.m-${NAME} .hint { font-size: 10.5px; padding: 3px 9px; bottom: 5px; }
}`;

function injectCSS() {
	if (document.querySelector(`style[data-mod="${NAME}"]`)) return;
	document.head.append(h('style', { 'data-mod': NAME }, CSS));
}

/** Octagon (8-DOP) polygon from intervals on KDOP8_AXES: clip the box by the two diagonal slabs. */
function kdopPolygon(bv) {
	const { lo, hi } = bv;
	let poly = [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]];
	const planes = [[KDOP8_AXES[2], hi[2]], [KDOP8_AXES[2].map(v => -v), -lo[2]], [KDOP8_AXES[3], hi[3]], [KDOP8_AXES[3].map(v => -v), -lo[3]]];
	for (const [n, c] of planes) { // keep n.x <= c
		const out = [];
		for (let i = 0; i < poly.length; i++) {
			const p = poly[i], q = poly[(i + 1) % poly.length];
			const dp = n[0] * p[0] + n[1] * p[1] - c, dq = n[0] * q[0] + n[1] * q[1] - c;
			if (dp <= 0) out.push(p);
			if ((dp < 0) !== (dq < 0) && dp !== dq) { const t = dp / (dp - dq); out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]); }
		}
		poly = out;
	}
	return poly;
}
const area = P => Math.abs(P.reduce((s, p, i) => { const q = P[(i + 1) % P.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
const boxPoly = b => [[b.lo[0], b.lo[1]], [b.hi[0], b.lo[1]], [b.hi[0], b.hi[1]], [b.lo[0], b.hi[1]]];
const segAt = (c, ang) => { const dx = Math.cos(ang) * L / 2, dy = Math.sin(ang) * L / 2; return [[c[0] - dx, c[1] - dy], [c[0] + dx, c[1] + dy]]; };
const norm180 = a => { let d = (a / DEG) % 180; if (d < 0) d += 180; return d; };
function segDist(p, a, b) {
	const ex = b[0] - a[0], ey = b[1] - a[1], ee = ex * ex + ey * ey;
	const t = ee > 0 ? Math.min(1, Math.max(0, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / ee)) : 0;
	return Math.hypot(p[0] - a[0] - t * ex, p[1] - a[1] - t * ey);
}

export async function mount(root) {
	injectCSS();
	root.classList.add(`m-${NAME}`);
	const D = await loadJSON('assets/data/star2d.json');
	const cage = Cage2D.fromLoops(D.loops);

	// ---- cached walks (CPU, once): spheres, 8-DOP and AABB of each
	const step = Math.floor(D.verts.length / NPTS);
	const pts = Array.from({ length: NPTS }, (_, i) => D.verts[(i * step + 7) % D.verts.length]);
	const walks = [];
	let nSph = 0;
	pts.forEach((p, i) => { for (let k = 0; k < NWALK; k++) { const w = walk(cage, p, pointSeed(3, i), k); walks.push(w); nSph += w.spheres.length; } });
	const NW = walks.length;
	const sph = new Float64Array(3 * nSph), s0 = new Int32Array(NW + 1);
	{ let o = 0; walks.forEach((w, j) => { s0[j] = o; for (const s of w.spheres) { sph[3 * o] = s.c[0]; sph[3 * o + 1] = s.c[1]; sph[3 * o + 2] = s.r; o++; } }); s0[NW] = o; }
	const exactHit = (j, a, b) => {
		for (let o = s0[j]; o < s0[j + 1]; o++) if (sphereHitsSegment([sph[3 * o], sph[3 * o + 1]], sph[3 * o + 2], a, b)) return true;
		return false;
	};
	/** true hits (% of all walks) and false positives (AABB / 8-DOP, % of the walks that do not meet the cut) */
	function rates(a, b) {
		let hit = 0, fa = 0, fk = 0;
		for (let j = 0; j < NW; j++) {
			const w = walks[j];
			if (!bvHitsSegment(w.aabb, a, b)) continue;
			const kh = bvHitsSegment(w.kdop, a, b);
			if (exactHit(j, a, b)) { hit++; continue; }
			fa++; if (kh) fk++;
		}
		const neg = Math.max(1, NW - hit);
		return { hit: 100 * hit / NW, fa: 100 * fa / neg, fk: 100 * fk / neg };
	}

	// ---- hero walk: diagonal, so its box has empty corners while the octagon hugs it (deterministic)
	const hero = (() => {
		let best = -1, bj = 0;
		for (let j = 0; j < NW; j++) {
			const w = walks[j], n = w.spheres.length;
			const sx = w.aabb.hi[0] - w.aabb.lo[0], sy = w.aabb.hi[1] - w.aabb.lo[1], sz = Math.max(sx, sy);
			if (n < 6 || n > 18 || sz < 0.14 || sz > 0.3 || w.spheres[0].r < 0.2 * sz) continue;
			const diag = 1 - area(kdopPolygon(w.kdop)) / (sx * sy);
			if (diag < best) continue;
			// prefer walks with room around them, so the cut can rotate inside the domain
			const cx = (w.aabb.lo[0] + w.aabb.hi[0]) / 2, cy = (w.aabb.lo[1] + w.aabb.hi[1]) / 2;
			let inside = 0;
			for (let u = -3; u <= 3; u++) for (let v = -3; v <= 3; v++) inside += cage.contains([cx + u * sz / 3, cy + v * sz / 3]);
			const score = inside >= 36 ? diag : diag * 0.3;
			if (score > best) { best = score; bj = j; }
		}
		const w = walks[bj];
		return { j: bj, w, oct: kdopPolygon(w.kdop), box: boxPoly(w.aabb), score: best };
	})();
	const hw = hero.w;
	const classify = (a, b) => { // 0 miss, 1 box-only false alarm, 2 true hit, 3 other (octagon false alarm too)
		if (!bvHitsSegment(hw.aabb, a, b)) return 0;
		if (exactHit(hero.j, a, b)) return 2;
		return bvHitsSegment(hw.kdop, a, b) ? 3 : 1;
	};
	// cut centre: near an empty corner of the box, so rotating it gives a miss, a box-only false alarm and a true hit
	const pick = (() => {
		const { lo, hi } = hw.aabb, mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2];
		let best = null;
		for (const [sx, sy] of [[1, 1], [-1, 1], [-1, -1], [1, -1]]) {
			const corner = [sx > 0 ? hi[0] : lo[0], sy > 0 ? hi[1] : lo[1]];
			for (let d = -0.04; d <= 0.061; d += 0.01) for (let e = -0.02; e <= 0.021; e += 0.02) {
				const c = [corner[0] + sx * d * Math.SQRT1_2 - sy * e * Math.SQRT1_2, corner[1] + sy * d * Math.SQRT1_2 + sx * e * Math.SQRT1_2];
				if (!cage.contains(c)) continue;
				const cls = Array.from({ length: 180 }, (_, k) => classify(...segAt(c, k * DEG)));
				const n = [0, 1, 2].map(v => cls.filter(x => x === v).length);
				let room = 0; // angles at which the whole cut lies in the domain
				for (let k = 0; k < 180; k += 10) room += segAt(c, k * DEG).every(q => cage.contains(q));
				const score = Math.min(n[0], n[1] * 2, n[2]) * (0.4 + room / 18) - 0.001 * Math.hypot(c[0] - mid[0], c[1] - mid[1]);
				if (!best || score > best.score) best = { c, cls, score };
			}
		}
		// default angle: middle of the longest run of box-only false alarms (circular over 180)
		const cls = best.cls;
		let run = 0, bestRun = 0, end = 0;
		for (let k = 0; k < 360; k++) { run = cls[k % 180] === 1 ? run + 1 : 0; if (run > bestRun && run <= 180) { bestRun = run; end = k; } }
		const a0 = end - (bestRun - 1) / 2;
		// sweep range: from the nearest miss on one side to the nearest true hit on the other (unwrapped degrees)
		const near = (v, dir) => { for (let s = 1; s < 180; s++) { const k = Math.round(a0 + dir * s); if (cls[((k % 180) + 180) % 180] === v) return a0 + dir * s; } return a0 + dir * 30; };
		let lo2 = near(0, -1), hi2 = near(2, 1);
		if (hi2 - a0 > 60 || a0 - lo2 > 60) { lo2 = near(2, -1); hi2 = near(0, 1); }
		return { c: best.c, a0, sweep: [Math.min(lo2, hi2) - 8, Math.max(lo2, hi2) + 8] };
	})();

	// ---- view: square around the hero's box, 2.1x its larger side
	const viewBox = (() => {
		const { lo, hi } = hw.aabb;
		const side = Math.min(0.94, 2.1 * Math.max(hi[0] - lo[0], hi[1] - lo[1]));
		const cx = Math.min(0.97 - side / 2, Math.max(0.03 + side / 2, (lo[0] + hi[0]) / 2)), cy = Math.min(0.97 - side / 2, Math.max(0.03 + side / 2, (lo[1] + hi[1]) / 2));
		return [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2];
	})();

	// ---- DOM
	const panelsEl = h('div', { class: 'm4-panels' });
	root.append(panelsEl);
	const mk = (title, bv, poly) => {
		const p = h('div', { class: 'm4-panel' }, h('div', { class: 'panel-title' }, title));
		panelsEl.append(p);
		const st = makeStage(p, { aspect: 1, names: ['ink'], maxHeight: '62vh' });
		const view = makeView(st, viewBox, 0);
		const verdict = h('div', { class: 'm4-verdict' }, '');
		st.el.append(verdict);
		const num = h('b', {}, '–'), spark = h('canvas', {});
		p.append(h('div', { class: 'm4-num' }, num, h('span', {}, 'false positives'), spark));
		return { st, view, ctx: st.ctx('ink'), verdict, num, spark, sctx: spark.getContext('2d'), bv, poly, state: -1, flip: -9 };
	};
	const P = [mk('Box (AABB)', hw.aabb, hero.box), mk('8-DOP', hw.kdop, hero.oct)];
	const ctl = controls(root);
	let cut = { c: pick.c.slice(), ang: pick.a0 * DEG };
	const angIn = slider(ctl, 'angle', { min: 0, max: 180, step: 1, value: Math.round(norm180(cut.ang)), oninput: v => { userAct(); cut.ang = v * DEG; dirty = true; } });
	const hn = hint(P[0].st, 'Drag to rotate the cut');

	// ---- derived state
	let cur = null, curve = null, pending = null, curveKey = '', dirty = true, touched = false, now = 0;
	function update() {
		const [a, b] = segAt(cut.c, cut.ang);
		cur = rates(a, b);
		P[0].num.textContent = cur.fa.toFixed(1) + '%';
		P[1].num.textContent = cur.fk.toFixed(1) + '%';
		const key = cut.c.map(v => v.toFixed(4)).join();
		if (key !== curveKey) { curveKey = key; pending = { c: cut.c.slice(), out: [] }; }
	}
	/** advance the sparkline curve for the current centre within a small time budget */
	function stepCurve() {
		if (!pending) return false;
		const t0 = performance.now();
		while (pending.out.length < NANG && performance.now() - t0 < 6) pending.out.push(rates(...segAt(pending.c, Math.PI * pending.out.length / NANG)));
		if (pending.out.length < NANG) return false;
		// light circular smoothing (a cut at d and d+180 is the same cut), so the curves show the trend, not sampling jitter
		const K = [1, 4, 6, 4, 1], raw = pending.out;
		curve = raw.map((_, i) => {
			const o = { fa: 0, fk: 0 };
			K.forEach((w, k) => { const r = raw[(i + k - 2 + NANG) % NANG]; o.fa += w * r.fa / 16; o.fk += w * r.fk / 16; });
			return o;
		});
		pending = null;
		return true;
	}

	// ---- drawing
	function path(ctx, view, pts, close = true) {
		ctx.beginPath();
		pts.forEach((p, i) => { const q = view.toPx(p); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
		if (close) ctx.closePath();
	}
	function drawPanel(g, a, b, exact) {
		const { ctx, view, st } = g;
		begin(ctx, st);
		drawDomain(ctx, view, cage);
		drawCage(ctx, view, cage, { lw: 2, dot: 2.6 });
		for (const sp of hw.spheres) drawSphere(ctx, view, sp.c, sp.r, exact && sphereHitsSegment(sp.c, sp.r, a, b) ? 'hit' : 'walk', { alpha: 0.55 });
		ctx.strokeStyle = 'rgba(26,26,26,.6)'; ctx.lineWidth = 1; ctx.lineJoin = 'round';
		path(ctx, view, hw.spheres.map(q => q.c), false); ctx.stroke();
		const p0 = view.toPx(hw.spheres[0].c);
		ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(p0[0], p0[1], 3, 0, 7); ctx.fill();
		// the bounding volume
		const vh = bvHitsSegment(g.bv, a, b);
		if (g.state !== -1 && g.state !== +vh) g.flip = now;
		g.state = +vh;
		const f = Math.max(0, 1 - ease(Math.min(1, (now - g.flip) / 0.5)));
		path(ctx, view, g.poly);
		if (vh && !exact) { ctx.fillStyle = 'rgba(191,78,78,.10)'; ctx.fill(); }
		ctx.strokeStyle = vh ? C.red : GREY; ctx.lineWidth = 2.2 + 2 * f; ctx.stroke();
		// the cut + centre handle
		const pa = view.toPx(a), pb = view.toPx(b), pc = view.toPx(cut.c);
		ctx.lineCap = 'round'; ctx.strokeStyle = C.purple; ctx.lineWidth = 3.4;
		ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
		ctx.fillStyle = '#fff'; ctx.lineWidth = 2.2;
		ctx.beginPath(); ctx.arc(pc[0], pc[1], 5, 0, 7); ctx.fill(); ctx.stroke();
		// verdict
		const [txt, col] = exact ? ['re-walk', C.red] : vh ? ['false positive', C.red] : ['reused', C.blue];
		if (g.verdict.textContent !== txt) { g.verdict.textContent = txt; g.verdict.style.color = col; }
	}
	function drawSpark(g, key, ymax) {
		const { spark, sctx } = g, dpr = g.st.dpr;
		if (spark.width !== Math.round(SPW * dpr)) { spark.width = Math.round(SPW * dpr); spark.height = Math.round(SPH * dpr); }
		sctx.setTransform(dpr, 0, 0, dpr, 0, 0); sctx.clearRect(0, 0, SPW, SPH);
		const x0 = 5, x1 = SPW - 5, y0 = SPH - 3, y1 = 5;
		const X = d => x0 + (x1 - x0) * d / 180, Y = v => y0 + (y1 - y0) * Math.min(1, v / ymax);
		sctx.strokeStyle = C.line; sctx.lineWidth = 1;
		sctx.beginPath(); sctx.moveTo(x0, y0 + 0.5); sctx.lineTo(x1, y0 + 0.5); sctx.stroke();
		if (!curve) return;
		const at = d => { const u = (d / 180) * NANG, i = Math.floor(u) % NANG, t = u - Math.floor(u); return curve[i][key] * (1 - t) + curve[(i + 1) % NANG][key] * t; };
		const pts = []; for (let d = 0; d <= 180; d += 2.5) pts.push([X(d), Y(at(d % 180))]);
		sctx.beginPath(); sctx.moveTo(x0, y0); pts.forEach(q => sctx.lineTo(q[0], q[1])); sctx.lineTo(x1, y0); sctx.closePath();
		sctx.fillStyle = 'rgba(26,26,26,.07)'; sctx.fill();
		sctx.strokeStyle = C.ink; sctx.lineWidth = 1.8; sctx.lineJoin = 'round'; sctx.lineCap = 'round';
		sctx.beginPath(); pts.forEach((q, i) => i ? sctx.lineTo(q[0], q[1]) : sctx.moveTo(q[0], q[1])); sctx.stroke();
		const d = norm180(cut.ang), yd = Y(at(d));
		sctx.fillStyle = '#fff'; sctx.beginPath(); sctx.arc(X(d), yd, 4, 0, 7); sctx.fill();
		sctx.fillStyle = C.purple; sctx.beginPath(); sctx.arc(X(d), yd, 2.9, 0, 7); sctx.fill();
	}
	function draw() {
		const [a, b] = segAt(cut.c, cut.ang);
		const exact = exactHit(hero.j, a, b);
		for (const g of P) drawPanel(g, a, b, exact);
		const ymax = curve ? Math.max(2, ...curve.map(c => c.fa)) * 1.05 : 1;
		drawSpark(P[0], 'fa', ymax); drawSpark(P[1], 'fk', ymax);
	}

	// ---- interaction: drag the handle or the segment to move the cut, anywhere else to rotate it
	let grab = null;
	for (const g of P) {
		onPointer(g.st.canvases.ink, g.view, {
			down(p) {
				userAct();
				const [a, b] = segAt(cut.c, cut.ang), px = 1 / g.view.s;
				if (Math.hypot(p[0] - cut.c[0], p[1] - cut.c[1]) < 20 * px || segDist(p, a, b) < 10 * px) grab = { kind: 'move', off: [cut.c[0] - p[0], cut.c[1] - p[1]] };
				else { grab = { kind: 'rotate' }; rotateTo(p); }
			},
			move(p) {
				if (!grab) return;
				if (grab.kind === 'move') {
					const [x0, y0, x1, y1] = viewBox;
					cut = { ...cut, c: [Math.min(x1, Math.max(x0, p[0] + grab.off[0])), Math.min(y1, Math.max(y0, p[1] + grab.off[1]))] };
				} else rotateTo(p);
				angIn.value = String(Math.round(norm180(cut.ang)));
				dirty = true;
			},
			up() { grab = null; },
		});
	}
	function rotateTo(p) { // the segment is symmetric: pick the branch closest to the current angle
		const t = Math.atan2(p[1] - cut.c[1], p[0] - cut.c[0]);
		cut = { ...cut, ang: t + Math.PI * Math.round((cut.ang - t) / Math.PI) };
		angIn.value = String(Math.round(norm180(cut.ang))); dirty = true;
	}
	function userAct() { if (!touched) { touched = true; hn.hide(); } }

	// ---- loop: draw only when something changed, a pulse is fading or the sparkline is being computed
	let sweepT = 0;
	const loop = makeLoop((dt, t) => {
		now = t;
		if (!touched && !reducedMotion) { // gentle eased sweep through miss -> false alarm -> true hit and back
			sweepT += dt;
			const [s0a, s1a] = pick.sweep, u = 0.5 - 0.5 * Math.cos(sweepT * 0.55);
			cut.ang = (s0a + (s1a - s0a) * ease(u)) * DEG;
			angIn.value = String(Math.round(norm180(cut.ang)));
			dirty = true;
		}
		let redraw = P.some(g => now - g.flip < 0.55);
		if (dirty) { update(); dirty = false; redraw = true; }
		if (pending && stepCurve()) redraw = true;
		if (redraw) draw();
	});
	P[0].st.onResize(() => { if (cur) draw(); });
	P[1].st.onResize(() => { if (cur) draw(); });
	update(); while (pending) stepCurve(); draw();
	return {
		start() { loop.start(); },
		stop() { loop.stop(); },
		destroy() { loop.stop(); root.replaceChildren(); },
		_debug: { rates, get cut() { return cut; }, hero, pick, get curve() { return curve; }, setAngle(d) { cut.ang = d * DEG; angIn.value = String(Math.round(d)); dirty = true; update(); draw(); return P.map(g => g.verdict.textContent); } },
	};
}

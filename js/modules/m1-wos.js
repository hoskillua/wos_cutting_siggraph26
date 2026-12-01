// m1-wos: walk on spheres, told as a story. One walk at a time jumps on largest empty circles until it lands on the
// cage; then landing dots rain in, each tinted by the selected vertex's value there. Their mean is the readout, and
// the same average at every point (GPU heat map of that vertex's harmonic coordinate) fades in underneath.
import { Cage2D, walk, coordinates } from '../core/wos2d.js';
import { createHeatmap } from '../core/gpu-wos.js';
import {
	C, reducedMotion, loadJSON, h, makeStage, makeView, begin, drawDomain, drawMesh, meshBoundary, drawCage, drawSphere, onPointer, makeLoop, controls, stat, hint,
} from '../core/ui.js';

const NAME = 'm1-wos';
const STYLE = `
.m-m1-wos .layer-heat { opacity: 0; transition: opacity 1.8s ease; }
.m-m1-wos.m1-heat .layer-heat { opacity: .6; }
.m-m1-wos .m1-n { font: 600 12px/1 var(--font); color: var(--muted); min-width: 9ch; font-variant-numeric: tabular-nums; }
.m-m1-wos .m1-ramp { display: inline-flex; align-items: center; gap: 6px; font: 700 12px/1 var(--font); color: var(--muted); }
.m-m1-wos .m1-ramp i { width: 64px; height: 8px; border-radius: 99px; opacity: .6;
	background: linear-gradient(90deg, #fff, #c5efef 33%, #4ebfbf 66%, #1e6b72); box-shadow: inset 0 0 0 1px #d3e6e6; }
.m-m1-wos .stat b { min-width: 3.2ch; text-align: center; }
.m-m1-wos .hint { top: auto; bottom: 10px; }
@media (prefers-reduced-motion: reduce) { .m-m1-wos .layer-heat { transition: none; } }
`;

const SEED = 7;
const EST_MAX = 4096;          // walks averaged for the readout
const N_SLOW = 3, N_WALK = 16; // walks drawn: the first slowly, the rest quickly, one at a time
const N_DOTS = 400;            // landing dots shown
const SLOW_MAX = 3, FAST_T = 0.35, RAIN_DT = 0.06, POP = 0.3, RING = 0.6;
const HEAT_TARGET = 2048, HEAT_MAX_BATCH = 16;

const ease = {
	out: t => 1 - Math.pow(1 - t, 3),
	inOut: t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2),
	back: t => { const c = 1.9; return 1 + (c + 1) * Math.pow(t - 1, 3) + c * Math.pow(t - 1, 2); },
};
const clamp01 = x => Math.max(0, Math.min(1, x));
const lerp = (a, b, t) => a + (b - a) * t;

function injectStyle() {
	if (document.querySelector(`style[data-mod="${NAME}"]`)) return;
	document.head.append(h('style', { 'data-mod': NAME }, STYLE));
}

/** Step timing of one walk: steps get quicker as the circles shrink; slow walks capped, fast walks squeezed. */
function timeline(r, fast) {
	const S = r.spheres, n = Math.max(0, S.length - 1), R0 = Math.max(1e-6, S[0].r);
	const dur = [];
	for (let j = 0; j < n; j++) dur.push(0.12 + 0.7 * Math.sqrt(S[j].r / R0));
	let total = dur.reduce((a, b) => a + b, 0);
	const cap = fast ? FAST_T : SLOW_MAX;
	if (total > 0 && (fast || total > cap)) { const f = cap / total; for (let j = 0; j < n; j++) dur[j] *= f; total = cap; }
	const cum = [0]; for (const d of dur) cum.push(cum[cum.length - 1] + d);
	return { r, dur, cum, total, fast, fade: fast ? 0.12 : 0.4 };
}

export async function mount(root) {
	injectStyle();
	root.classList.add('m-' + NAME);
	const data = await loadJSON('assets/data/star2d.json');
	const cage = Cage2D.fromLoops(data.loops);
	const V = cage.verts.length;

	// ---------------------------------------------------------------- stage
	const narrow = root.clientWidth < 560;
	const stage = makeStage(root, { aspect: narrow ? 1 : 1.5, names: ['dom', 'heat', 'ink'] });
	const view = makeView(stage, [0.03, 0.03, 0.97, 0.97], narrow ? 6 : 12);
	const ink = stage.ctx('ink'), el = stage.canvases.ink;
	const heat = createHeatmap(stage.canvases.heat, { res: 120 });
	heat.setCage(cage);
	heat.setLines(false); // plain shading, no contour lines
	let heatBatch = heat.backend === 'gpu' ? 2 : 1, heatDirty = true, dirty = true;

	// initial state: the point near the body's centre (big first circle), and the vertex that weighs most there
	const cen = cage.verts.reduce((a, p) => [a[0] + p[0] / V, a[1] + p[1] / V], [0, 0]);
	let q = [cen[0] + 0.04, cen[1] + 0.06];
	if (!cage.contains(q)) q = [0.5, 0.5];
	const w0 = coordinates(cage, q, 600, 3);
	let sel = 0;
	for (let i = 1; i < V; i++) if (w0[i] > w0[sel]) sel = i;
	heat.setVertex(sel);
	const dom = stage.ctx('dom'), starB = meshBoundary(data.tris);
	const fitHeat = () => {
		const b = view.stageBox(); heat.setView(b[0], b[1], b[2], b[3]); heatDirty = dirty = true;
		// grey cage interior and the embedded star's fill sit under the heat map; the star's outline is drawn on top
		begin(dom, stage); drawDomain(dom, view, cage); drawMesh(dom, view, data.verts, data.tris, { boundary: starB, outline: null });
	};
	stage.onResize(fitHeat);
	fitHeat();

	// ---------------------------------------------------------------- readout
	const ctl = controls(root);
	const sW = stat(ctl, 'weight');
	const nEl = h('span', { class: 'm1-n' });
	ctl.append(nEl, h('span', { class: 'm1-ramp', 'aria-hidden': 'true' }, '0', h('i'), '1'));
	const hn = hint(stage, 'Drag the point · tap a vertex');
	let hinted = false;
	function interacted() { if (!hinted) { hinted = true; hn.hide(); } }

	// ---------------------------------------------------------------- walks and landings (lazy, time-budgeted)
	const landF = new Int32Array(EST_MAX), landT = new Float32Array(EST_MAX), landX = new Float32Array(2 * EST_MAX);
	const popAt = new Float32Array(N_DOTS);
	const walks = [];                         // full walks k < N_WALK (for the animation)
	const accR = new Float64Array(V);         // boundary values summed over the revealed walks
	let nComp = 0, kR = 0, nR = 0, lastPop = -1e9;
	let T = 0;                                // module clock (s), advances only while running

	function computeUpTo(n, budgetMs) {
		const t0 = performance.now();
		while (nComp < n && performance.now() - t0 < budgetMs) {
			for (let b = 0; b < 16 && nComp < n; b++, nComp++) {
				const k = nComp, r = walk(cage, q, SEED, k);
				if (k < N_WALK) walks[k] = r;
				if (r.land) { landF[k] = r.land.f; landT[k] = r.land.t; landX[2 * k] = r.land.x[0]; landX[2 * k + 1] = r.land.x[1]; }
				else landF[k] = -1;
			}
		}
	}
	function reveal(upTo) {
		while (kR < upTo && kR < nComp) {
			const k = kR++, f = landF[k];
			if (f >= 0) { for (const [v, w] of cage.boundaryValue({ f, t: landT[k] })) accR[v] += w; nR++; }
			if (k < N_DOTS) { popAt[k] = reducedMotion ? -1e9 : T; lastPop = T; }
		}
	}
	const valueAt = k => {
		const f = landF[k]; if (f < 0) return 0;
		const s = cage.segs[f], t = landT[k];
		return (s[0] === sel ? 1 - t : 0) + (s[1] === sel ? t : 0);
	};

	// ---------------------------------------------------------------- the story
	// phases: 'drag' (point held) -> 'walk' (16 walks, one at a time) -> 'rain' (dots to 400) -> 'fill' (quietly to 4096) -> 'done'
	let phase = 'walk', sk = 0, st0 = 0, cur = null, rainNext = 0;
	function clear(next) {
		nComp = kR = nR = 0; accR.fill(0); walks.length = 0; cur = null; sk = 0;
		root.classList.remove('m1-heat');
		phase = next; dirty = true;
	}
	function restart() {
		clear('walk'); st0 = T + 0.35;
		if (!reducedMotion) return;
		computeUpTo(EST_MAX, 60); reveal(EST_MAX);
		root.classList.add('m1-heat');
		phase = nComp < EST_MAX ? 'fill' : 'done';
	}
	function story() {
		if (phase === 'walk') {
			if (nComp <= sk) computeUpTo(sk + 1, 1e9);
			if (!cur || cur.k !== sk) { cur = timeline(walks[sk], sk >= N_SLOW); cur.k = sk; }
			const tau = T - st0;
			if (tau >= cur.total) reveal(sk + 1);
			if (tau >= cur.total + cur.fade) {
				sk++; cur = null; st0 = T + (sk < N_SLOW ? 0.25 : 0.03);
				if (sk >= N_WALK) { phase = 'rain'; rainNext = T; root.classList.add('m1-heat'); }
			}
			return true;
		}
		if (phase === 'rain') {
			if (T >= rainNext) {
				rainNext = T + RAIN_DT;
				const n = Math.min(N_DOTS, kR + Math.max(1, Math.round(kR * 0.1)));
				computeUpTo(n, 1e9); reveal(n);
			}
			if (kR >= N_DOTS) phase = 'fill';
			return true;
		}
		if (phase === 'fill') { reveal(kR + (reducedMotion ? EST_MAX : 64)); if (kR >= EST_MAX) phase = 'done'; }
		return false;
	}

	let shownW = '', shownN = '';
	function updateStats() {
		const w = nR ? (accR[sel] / nR).toFixed(2) : '–';
		const n = kR ? kR.toLocaleString('en-US') + (kR === 1 ? ' walk' : ' walks') : '';
		if (w !== shownW) { sW.set(w); shownW = w; }
		if (n !== shownN) { nEl.textContent = n; shownN = n; }
	}

	// ---------------------------------------------------------------- drawing
	function drawWalk(w, tau, dim = 1) {
		const S = w.r.spheres, n = S.length - 1;
		const fo = dim * (1 - ease.out(clamp01((tau - w.total) / w.fade)));
		if (fo <= 0 || tau < 0) return;
		// the walk as one union of its circles (paper style): a single path, stroked wide then filled, so only the outer
		// boundary keeps a full outline and the inner arcs show faintly through the translucent fill
		const lw = w.fast ? 1 : 1.4;
		ink.save(); ink.beginPath();
		for (let j = 0; j < n; j++) {
			if (tau < w.cum[j]) break;
			const u = (tau - w.cum[j]) / w.dur[j];
			const rr = S[j].r * (u < 1 ? ease.out(clamp01(u / 0.55)) : 1), c = view.toPx(S[j].c);
			ink.moveTo(c[0] + rr * view.s, c[1]); ink.arc(c[0], c[1], rr * view.s, 0, 2 * Math.PI);
		}
		ink.globalAlpha = fo * (w.fast ? 0.55 : 0.9);
		ink.strokeStyle = C.walkStroke; ink.lineWidth = 2 * lw; ink.stroke();
		ink.globalAlpha = fo * (w.fast ? 0.45 : 0.82); ink.fillStyle = C.walkFill; ink.fill();
		ink.restore();
		// path up to the walker
		ink.save(); ink.globalAlpha = fo; ink.lineCap = 'round'; ink.lineJoin = 'round';
		ink.strokeStyle = C.ink; ink.lineWidth = w.fast ? 0.7 : 1; ink.beginPath();
		let head = view.toPx(S[0].c); ink.moveTo(head[0], head[1]);
		for (let j = 0; j < n; j++) {
			if (tau < w.cum[j]) break;
			const v = clamp01(((tau - w.cum[j]) / w.dur[j] - 0.55) / 0.45);
			if (v <= 0) break;
			const a = view.toPx(S[j].c), b = view.toPx(S[j + 1].c), e = ease.inOut(v);
			head = [lerp(a[0], b[0], e), lerp(a[1], b[1], e)];
			ink.lineTo(head[0], head[1]);
			if (v < 1) break;
		}
		ink.stroke();
		ink.fillStyle = C.ink; ink.beginPath(); ink.arc(head[0], head[1], w.fast ? 2.2 : 3, 0, 7); ink.fill();
		ink.restore();
	}

	function drawDots() {
		const nd = Math.min(kR, N_DOTS);
		ink.lineWidth = 0.8; ink.strokeStyle = 'rgba(26,26,26,0.55)';
		for (let k = 0; k < nd; k++) {
			if (landF[k] < 0) continue;
			const age = (T - popAt[k]) / POP, s = age >= 1 ? 1 : ease.back(clamp01(age));
			if (s <= 0.01) continue;
			const v = valueAt(k);
			ink.fillStyle = `rgb(${Math.round(255 - 208 * v)},${Math.round(255 - 95 * v)},${Math.round(255 - 95 * v)})`;
			const p = view.toPx([landX[2 * k], landX[2 * k + 1]]);
			ink.beginPath(); ink.arc(p[0], p[1], 2.6 * s, 0, 7); ink.fill(); ink.stroke();
			const ra = (T - popAt[k]) / RING;
			if (k < N_SLOW && ra >= 0 && ra < 1) { // a soft ring marks the landing of each slow walk
				ink.save(); ink.globalAlpha = 0.6 * (1 - ra); ink.strokeStyle = C.walkStroke; ink.lineWidth = 1.5;
				ink.beginPath(); ink.arc(p[0], p[1], 3 + 12 * ease.out(ra), 0, 7); ink.stroke(); ink.restore();
			}
		}
	}

	let hoverQ = false, hoverV = -1, dragging = false, moved = false, staticWalk = null;
	function draw() {
		begin(ink, stage);
		const vp = view.toPx(cage.verts[sel]);
		ink.fillStyle = 'rgba(78,191,191,0.30)'; ink.beginPath(); ink.arc(vp[0], vp[1], 13, 0, 7); ink.fill();
		drawMesh(ink, view, data.verts, data.tris, { boundary: starB, fill: 'rgba(0,0,0,0)', lw: 2.6 });
		drawCage(ink, view, cage, { lw: 2.2, dot: 3.2, highlight: sel });
		if (hoverV >= 0 && hoverV !== sel) {
			const p = view.toPx(cage.verts[hoverV]);
			ink.strokeStyle = C.ink; ink.lineWidth = 1.5; ink.beginPath(); ink.arc(p[0], p[1], 7, 0, 7); ink.stroke();
		}
		if (phase === 'drag') drawSphere(ink, view, q, cage.closest(q).d, 'walk', { alpha: 0.55 });
		else if (phase === 'walk' && cur && !reducedMotion) drawWalk(cur, T - st0);
		else if (walks[0]) { // once the story is told (or with reduced motion) the first walk stays as the figure's anchor
			if (!staticWalk || staticWalk.r !== walks[0]) staticWalk = timeline(walks[0], false);
			drawWalk(staticWalk, staticWalk.total, 0.9);
		}
		drawDots();
		// query point
		const p = view.toPx(q), R = (dragging || hoverQ) ? 11 : 9;
		ink.save(); ink.shadowColor = 'rgba(0,0,0,0.25)'; ink.shadowBlur = 8; ink.shadowOffsetY = 2;
		ink.fillStyle = '#fff'; ink.beginPath(); ink.arc(p[0], p[1], R, 0, 7); ink.fill(); ink.restore();
		ink.strokeStyle = C.ink; ink.lineWidth = 2.5; ink.beginPath(); ink.arc(p[0], p[1], R, 0, 7); ink.stroke();
		ink.fillStyle = C.ink; ink.beginPath(); ink.arc(p[0], p[1], 3, 0, 7); ink.fill();
	}

	// ---------------------------------------------------------------- interaction
	const isTouch = e => e.pointerType === 'touch' || e.pointerType === 'pen';
	const pxDist = (a, b) => { const p = view.toPx(a), s = view.toPx(b); return Math.hypot(p[0] - s[0], p[1] - s[1]); };
	function nearestVertex(p, rad) {
		let best = -1, bd = rad;
		for (let i = 0; i < V; i++) { const d = pxDist(p, cage.verts[i]); if (d < bd) { bd = d; best = i; } }
		return best;
	}
	const valid = p => cage.contains(p) && cage.closest(p).d > 0.004;
	function moveTo(p) {
		if (!valid(p)) return;
		if (!moved) { moved = true; clear('drag'); }
		q = p; dirty = true;
	}
	const detach = onPointer(el, view, {
		down(p, e) {
			interacted();
			const touch = isTouch(e);
			moved = false;
			if (pxDist(p, q) < (touch ? 30 : 20)) { dragging = true; dirty = true; return; }
			const v = nearestVertex(p, touch ? 20 : 13);
			if (v >= 0) {
				if (v !== sel) { sel = v; heat.setVertex(v); heatDirty = dirty = true; }
				return;
			}
			if (valid(p)) { dragging = true; moveTo(p); }
		},
		move(p) { if (dragging) moveTo(p); },
		up() { if (dragging) { dragging = false; dirty = true; if (moved) restart(); } },
		hover(p) {
			const hq = pxDist(p, q) < 20, hv = hq ? -1 : nearestVertex(p, 13);
			if (hq !== hoverQ || hv !== hoverV) dirty = true;
			hoverQ = hq; hoverV = hv;
			el.style.cursor = hoverQ ? 'grab' : hoverV >= 0 ? 'pointer' : cage.contains(p) ? 'crosshair' : 'default';
		},
	});
	el.addEventListener('pointerleave', () => { if (hoverQ || hoverV >= 0) dirty = true; hoverQ = false; hoverV = -1; });

	// ---------------------------------------------------------------- loop (idles once the story is told)
	let slow = 0, fast = 0;
	const loop = makeLoop(dt => {
		T += dt;
		let busy = phase !== 'drag' && story();
		if (phase !== 'drag' && nComp < EST_MAX) computeUpTo(EST_MAX, reducedMotion ? 8 : 3);
		if (T - lastPop < RING + 0.05) busy = true;
		if (root.classList.contains('m1-heat') && heat.samples < HEAT_TARGET) {
			heat.step(heatBatch); heatDirty = true;
			// adapt the batch (walks per pixel per frame) to the frame time: GPU work is async, dt is our only clock
			if (dt > 0.026) { fast = 0; if (++slow > 6 && heatBatch > 1) { heatBatch--; slow = 0; } }
			else if (dt > 0 && dt < 0.019) { slow = 0; if (++fast > 20 && heatBatch < HEAT_MAX_BATCH) { heatBatch++; fast = 0; } }
		}
		if (heatDirty) { heat.draw(); heatDirty = false; }
		updateStats();
		if (busy || dirty) { draw(); dirty = false; }
	});

	restart();
	updateStats(); draw();

	return {
		start() { heatDirty = dirty = true; loop.start(); },
		stop() { loop.stop(); },
		destroy() { loop.stop(); detach(); heat.destroy(); root.textContent = ''; },
	};
}

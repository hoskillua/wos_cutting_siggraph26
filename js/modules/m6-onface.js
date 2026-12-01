// m6-onface: "nothing to walk" (paper Sec. 6 case 2, Fig. 8 middle). A cut enters one long cage edge and splits it
// with a new vertex. Walks that landed on that edge but never meet the cut keep their paths: only the value at their
// landing point is re-evaluated on the two new pieces (a tent that is 1 at the new vertex). Drag the cut along the edge.
import { Cage2D, walk, pointSeed, slitCage, classify, onFaceUpdate } from '../core/wos2d.js';
import { C, reducedMotion, loadJSON, h, makeStage, makeView, begin, drawDomain, drawCage, drawSphere, onPointer, makeLoop, stat, hint } from '../core/ui.js';
import { ease, easeIO } from './m3-knife.js';

const NAME = 'm6-onface';
const F = 11;                 // longest edge of the star cage (bottom-right arm), the one most walks land on
const NPTS = 60, NWALK = 24;  // ~1,440 cached walks from interior points around that edge
const R_PTS = 0.5;            // start points within this distance of the edge midpoint
const KNIFE = 0.045;          // first step of the cut (world units); drawn and tested at this length
const A_MIN = 0.12, A_MAX = 0.8; // keep the knife off the edge ends, where the new vertex would nearly coincide with an old one
const GREEN = [63, 158, 84];

const CSS = `
.m-${NAME} .m6-stats { display: flex; justify-content: center; gap: 12px 48px; flex-wrap: wrap; margin-top: 14px; }
.m-${NAME} .m6-of { text-align: center; font-size: 12px; color: var(--muted); font-weight: 600; letter-spacing: .05em; text-transform: uppercase; margin-top: 6px; }
.m-${NAME} .stage .hint { top: auto; bottom: 10px; left: 12px; transform: none; }`;

export async function mount(root) {
	if (!document.querySelector(`style[data-mod="${NAME}"]`)) document.head.append(h('style', { 'data-mod': NAME }, CSS));
	root.classList.add(`m-${NAME}`);
	const D = await loadJSON('assets/data/star2d.json');
	const cage = Cage2D.fromLoops(D.loops);
	const [A, B] = cage.segAB(F), M = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2];
	const ex = B[0] - A[0], ey = B[1] - A[1], EL = Math.hypot(ex, ey);
	const N = [-ey / EL, ex / EL]; // interior normal (interior is on the left of a->b)
	const along = al => [A[0] + al * ex, A[1] + al * ey];

	// ---- cached walks (CPU, once)
	const near = D.verts.filter(p => Math.hypot(p[0] - M[0], p[1] - M[1]) < R_PTS);
	const stp = Math.max(1, near.length / NPTS);
	const pts = Array.from({ length: Math.min(NPTS, near.length) }, (_, i) => near[Math.floor(i * stp)]);
	const walks = [];
	pts.forEach((p, i) => { for (let k = 0; k < NWALK; k++) walks.push(walk(cage, p, pointSeed(11, i), k)); });
	const NW = walks.length;
	const onF = walks.map(w => !!w.land && w.land.f === F);
	const knife = al => { const E = along(al); return [E, [E[0] + KNIFE * N[0], E[1] + KNIFE * N[1]]]; };
	const modified = new Set([F]);

	// three hero walks on F: moderate size, well apart, and clear of the cut over the whole glide range
	const heroes = (() => {
		const cand = [];
		walks.forEach((w, j) => {
			if (!onF[j] || w.spheres.length < 5 || w.spheres.length > 28 || w.spheres[0].r >= 0.09) return;
			const sz = Math.max(w.kdop.hi[0] - w.kdop.lo[0], w.kdop.hi[1] - w.kdop.lo[1]);
			if (sz < 0.08 || sz > 0.26) return;
			let hits = 0;
			for (let al = 0.28; al <= 0.72; al += 0.04) { const [E, T] = knife(al); if (classify(w, E, T, modified) === 'rewalk') hits++; }
			cand.push({ j, w, hits, t: w.land.t, sz });
		});
		cand.sort((p, q) => p.hits - q.hits || Math.abs(p.sz - 0.17) - Math.abs(q.sz - 0.17));
		const out = [];
		for (const c of cand) if (out.length < 3 && out.every(o => Math.abs(o.t - c.t) > 0.22 && Math.floor(o.j / NWALK) !== Math.floor(c.j / NWALK))) out.push(c);
		return out;
	})();

	// ---- DOM
	const stage = makeStage(root, { aspect: 1.25, names: ['ink'], maxHeight: '62vh' });
	const view = makeView(stage, [0.44, 0.0, 0.98, 0.52], 14); // the whole arm with edge f, its tent side included; the body fades out at the borders
	const inset = makeView({ w: 64, h: 64, onResize() {} }, [0.05, 0.05, 0.95, 0.95], 2); // locator: whole star, top-right
	const ctx = stage.ctx('ink');
	const row = h('div', { class: 'm6-stats' }); root.append(row);
	const sOn = stat(row, 'on-face update', { color: C.amber });
	const sRe = stat(row, 're-walked', { color: C.red });
	root.append(h('div', { class: 'm6-of' }, 'of the walks that land on the split edge'));
	const hn = hint(stage, 'Drag the cut along the edge');
	const fitAspect = () => {
		const a = root.clientWidth < 560 ? '1' : '1.25';
		if (stage.el.style.aspectRatio !== a) { stage.el.style.aspectRatio = a; stage.el.style.maxWidth = `calc(62vh * ${a})`; } // keep the aspect when 62vh caps the height
	};
	fitAspect();

	// ---- state
	let alpha = 0.5, touched = false, running = false, dirty = true;
	let intro = reducedMotion ? 1 : 0, glideT = 0; // intro: 0..1 slit draw-in (0.4 s) then glow (0.5 s)
	const INTRO = 0.9, GLIDE = 2 * 9; // two slow glides, ending at 0.5
	const fate = new Uint8Array(NW), wE = new Float32Array(NW); // fate: 0 reuse, 1 on-face, 2 re-walk
	const counts = { onface: 0, rewalk: 0, reuse: 0, total: NW };
	const band = walks.map((_, j) => 3.5 + 8 * ((j * 0.6180339887) % 1)); // px inward offset of each landing dot on F
	const onFIdx = walks.map((_, j) => j).filter(j => onF[j]);
	let onFOrder = onFIdx;

	function update() {
		const [E, T] = knife(alpha);
		const cut = slitCage(cage, F, alpha, T);
		const cand = [F, cut.ids.rest];
		counts.onface = counts.rewalk = counts.reuse = 0;
		for (let j = 0; j < NW; j++) {
			const c = classify(walks[j], E, T, modified);
			fate[j] = c === 'rewalk' ? 2 : c === 'onface' ? 1 : 0;
			counts[c]++;
			if (fate[j] === 1) { const l = onFaceUpdate(cut.cage, walks[j].land, cand); wE[j] = l.f === F ? l.t : 1 - l.t; }
		}
		// draw order: plain, re-walk, then green by weight so the strongest green sits on top
		onFOrder = onFIdx.slice().sort((p, q) => (fate[p] === 1 ? 1 + wE[p] : fate[p] === 2 ? 0.5 : 0) - (fate[q] === 1 ? 1 + wE[q] : fate[q] === 2 ? 0.5 : 0));
		// shares among the walks that land on the split edge (each is either updated on the face or re-walked)
		let reF = 0; for (const j of onFIdx) if (fate[j] === 2) reF++;
		counts.onF = onFIdx.length; counts.rewalkOnF = reF;
		sOn.set(Math.round(100 * (onFIdx.length - reF) / onFIdx.length) + '%');
		sRe.set(Math.round(100 * reF / onFIdx.length) + '%');
	}

	function dot(p, r, fill, stroke, a = 1, off = 0) {
		const q = view.toPx(p);
		ctx.globalAlpha = a; ctx.beginPath(); ctx.arc(q[0] + N[0] * off, q[1] - N[1] * off, r, 0, 7);
		ctx.fillStyle = fill; ctx.fill(); ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke();
		ctx.globalAlpha = 1;
	}
	function draw() {
		const cutIn = ease(intro / 0.45), glow = ease((intro - 0.45) / 0.45);
		const [E, T] = knife(alpha);
		begin(ctx, stage);
		drawDomain(ctx, view, cage);
		drawCage(ctx, view, cage, { lw: 2, dot: 2.6 });
		// fade the rest of the star out towards the stage borders so the zoom reads as intentional, not cropped
		const FADE = 56;
		ctx.save(); ctx.globalCompositeOperation = 'destination-out';
		for (const [x0, y0, x1, y1, rx, ry, rw, rh] of [[0, 0, FADE, 0, 0, 0, FADE, stage.h], [stage.w, 0, stage.w - FADE, 0, stage.w - FADE, 0, FADE, stage.h],
			[0, 0, 0, FADE, 0, 0, stage.w, FADE], [0, stage.h, 0, stage.h - FADE, 0, stage.h - FADE, stage.w, FADE]]) {
			const g = ctx.createLinearGradient(x0, y0, x1, y1); g.addColorStop(0, 'rgba(0,0,0,1)'); g.addColorStop(1, 'rgba(0,0,0,0)');
			ctx.fillStyle = g; ctx.fillRect(rx, ry, rw, rh);
		}
		ctx.restore();
		// locator: the whole star, the zoomed edge in green
		{
			const ox = stage.w - 64 - 10, oy = 10, P = v => { const q = inset.toPx(v); return [ox + q[0], oy + q[1]]; };
			ctx.save(); ctx.globalAlpha = 0.9; ctx.beginPath();
			cage.segs.forEach(([i], f) => { const q = P(cage.verts[i]); f ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
			ctx.closePath(); ctx.fillStyle = C.domain; ctx.fill(); ctx.strokeStyle = C.cage; ctx.lineWidth = 1; ctx.stroke();
			const a = P(A), b = P(B); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
			ctx.strokeStyle = C.amber; ctx.lineWidth = 3; ctx.lineCap = 'round'; ctx.stroke(); ctx.restore();
		}
		// hero walks: static, faint; tinted only while their volume meets the cut
		for (const hw of heroes) {
			const hit = glow > 0 && fate[hw.j] === 2;
			for (const s of hw.w.spheres) drawSphere(ctx, view, s.c, s.r, hit ? 'hit' : 'walk', { alpha: 0.3, lw: 1 });
		}
		ctx.save(); ctx.globalAlpha = 0.5; ctx.strokeStyle = C.ink; ctx.lineWidth = 1; ctx.lineJoin = 'round';
		for (const hw of heroes) {
			ctx.beginPath();
			hw.w.spheres.forEach((s, i) => { const q = view.toPx(s.c); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
			const q = view.toPx(hw.w.land.x); ctx.lineTo(q[0], q[1]); ctx.stroke();
		}
		ctx.restore();
		for (const hw of heroes) { const q = view.toPx(hw.w.spheres[0].c); ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(q[0], q[1], 2.6, 0, 7); ctx.fill(); }
		// tent: weight of the new vertex along the edge, drawn just outside it
		if (glow > 0) {
			const o = [-N[0], N[1]], P = (w, off) => { const q = view.toPx(along(w)); return [q[0] + o[0] * off, q[1] + o[1] * off]; };
			const a0 = P(0, 10), b0 = P(1, 10), pk = P(alpha, 10 + 44 * glow);
			ctx.save(); ctx.lineJoin = 'round';
			ctx.beginPath(); ctx.moveTo(a0[0], a0[1]); ctx.lineTo(pk[0], pk[1]); ctx.lineTo(b0[0], b0[1]); ctx.closePath();
			ctx.fillStyle = `rgba(${GREEN},.16)`; ctx.fill();
			ctx.beginPath(); ctx.moveTo(a0[0], a0[1]); ctx.lineTo(pk[0], pk[1]); ctx.lineTo(b0[0], b0[1]);
			ctx.strokeStyle = C.amber; ctx.lineWidth = 2; ctx.stroke();
			ctx.restore();
		}
		// landing dots: other edges faint; on F white -> green by the new vertex's weight; re-walks on F light red
		const ink = 'rgba(26,26,26,.45)';
		for (let j = 0; j < NW; j++) if (walks[j].land && !onF[j]) dot(walks[j].land.x, 1.8, '#fff', ink, 0.25);
		for (const j of onFOrder) { // a thin band just inside the edge; re-walks first and quiet, on-face on top by weight
			const g = fate[j] === 1 ? wE[j] * glow : 0;
			if (fate[j] === 2 && glow > 0) dot(walks[j].land.x, 2.2, C.hitFill, C.red, 0.6, band[j]);
			else dot(walks[j].land.x, 3, `rgb(${GREEN.map(c => Math.round(255 + (c - 255) * g))})`, ink, 1, band[j]);
		}
		// the knife and the new vertex
		if (cutIn > 0) {
			const q = view.toPx(E), t = view.toPx([E[0] + (T[0] - E[0]) * cutIn, E[1] + (T[1] - E[1]) * cutIn]);
			ctx.lineCap = 'round'; ctx.strokeStyle = C.purple; ctx.lineWidth = 3.4;
			ctx.beginPath(); ctx.moveTo(q[0], q[1]); ctx.lineTo(t[0], t[1]); ctx.stroke();
			ctx.fillStyle = C.amber; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2.4;
			ctx.beginPath(); ctx.arc(q[0], q[1], 6 * cutIn, 0, 7); ctx.fill(); ctx.stroke();
		}
	}

	// ---- interaction: any press grabs the knife; the entry follows the pointer projected onto the edge
	const setFromPointer = p => {
		const al = ((p[0] - A[0]) * ex + (p[1] - A[1]) * ey) / (EL * EL);
		alpha = Math.min(A_MAX, Math.max(A_MIN, al)); dirty = true;
		if (!loop.running && running) frame();
	};
	onPointer(stage.canvases.ink, view, {
		down(p) { if (!touched) { touched = true; hn.hide(); } setFromPointer(p); },
		move: setFromPointer,
	});

	function frame() { if (dirty) { update(); dirty = false; } draw(); }
	const loop = makeLoop(dt => {
		let busy = false;
		if (intro < 1) { intro = Math.min(1, intro + dt / INTRO); busy = true; }
		if (!touched && glideT < GLIDE && intro >= 1) {
			glideT = Math.min(GLIDE, glideT + dt);
			const u = (glideT % 9) / 9; // 0.5 -> 0.32 -> 0.68 -> 0.5, eased
			alpha = 0.5 - 0.18 * Math.sin(2 * Math.PI * easeIO(u));
			dirty = busy = true;
		}
		if (dirty || busy) frame();
		if (!busy && !dirty && (touched || glideT >= GLIDE || reducedMotion)) loop.stop(); // idle: redraw only on input
	});
	if (reducedMotion) glideT = GLIDE;
	stage.onResize(() => { fitAspect(); view.fit(); frame(); });
	frame();
	return {
		start() { running = true; if (intro < 1 || (!touched && glideT < GLIDE)) loop.start(); else frame(); },
		stop() { running = false; loop.stop(); },
		destroy() { running = false; loop.stop(); root.replaceChildren(); },
		_debug: { get alpha() { return alpha; }, set alpha(v) { alpha = v; dirty = true; frame(); }, counts, heroes: heroes.map(x => x.j) },
	};
}

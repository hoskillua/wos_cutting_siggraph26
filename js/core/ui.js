// Shared UI helpers for the interactive figures: lazy mounting, canvases, the view transform,
// drawing cages / spheres / meshes in the paper's style, and small controls.

// Palette of the paper figures and talk slides (Fig. 3-8; slide SVGs).
export const C = {
	ink: '#1A1A1A', muted: '#6b6b6b', line: '#e6e6e6',
	cage: '#6D6D6D',      // cage outline (slides: #6D6D6D)
	domain: '#EFEFEF',    // cage interior (paper: #D9D9D9, lightened for overlays)
	blue: '#2FA0A0',      // reused walks (teal, readable as text); spheres use walkFill / walkStroke
	walkFill: '#E4FFFF', walkStroke: '#4EBFBF',
	red: '#BF4E4E',       // intersecting / re-walked walks; spheres use hitFill / red
	hitFill: '#FFE4E4',
	amber: '#3F9E54',     // on-face update (green: "modified faces" in Fig. 8). Name kept for the modules.
	resumeFill: '#FFFFE4', resumeStroke: '#BFBF4E', resumeDot: '#FFE100', resumeText: '#8D8D00', // re-walk steps (Fig. 5)
	purple: '#FF0000',    // cut geometry (red, as in every paper figure). Name kept for the modules.
	land: '#FFA658',      // landing points
	star: '#F8DAD7',      // embedded shape: very light salmon, thick black outline
	starLine: '#D8797B', starDark: '#B85C5F',
};

export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

export async function loadJSON(url) { const r = await fetch(url); if (!r.ok) throw new Error(url); return r.json(); }

/** Sphere styles, as tokens for drawSphere (flat fill + stroke like the paper and slides). Async for compatibility
 *  with modules written against the earlier sprite images: blue = walk, red = intersecting, resume = re-walk steps. */
export function loadSprites() {
	return Promise.resolve({ blue: { kind: 'walk' }, red: { kind: 'hit' }, resume: { kind: 'resume' } });
}
const SPHERE_STYLE = {
	walk: ['#E4FFFF', '#4EBFBF'],
	hit: ['#FFE4E4', '#BF4E4E'],
	resume: ['#FFFFE4', '#BFBF4E'],
};

/** Element helper: h('div', {class: 'x', onclick: f}, child, 'text') */
export function h(tag, attrs = {}, ...kids) {
	const el = document.createElement(tag);
	for (const [k, v] of Object.entries(attrs)) {
		if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
		else if (k === 'class') el.className = v;
		else if (v !== false && v != null) el.setAttribute(k, v === true ? '' : v);
	}
	for (const c of kids.flat()) if (c != null) el.append(c);
	return el;
}

/**
 * A stage: a box with fixed aspect ratio holding stacked canvases. Returns
 * { el, canvases: {name: canvas}, ctx(name) -> 2D context, w, h (CSS px), dpr, onResize(cb) }.
 * names: e.g. ['heat', 'ink'] (bottom to top). The last canvas receives pointer events.
 */
export function makeStage(parent, { aspect = 1, names = ['ink'], maxHeight = null } = {}) {
	const el = h('div', { class: 'stage' });
	el.style.aspectRatio = String(aspect);
	if (maxHeight) el.style.maxHeight = maxHeight;
	const canvases = {};
	for (const n of names) { const c = h('canvas', { class: `layer layer-${n}` }); canvases[n] = c; el.append(c); }
	parent.append(el);
	const st = { el, canvases, w: 1, h: 1, dpr: 1, _cbs: [], ctx: n => canvases[n].getContext('2d'), onResize(cb) { st._cbs.push(cb); } };
	const fit = () => {
		const r = el.getBoundingClientRect();
		st.dpr = Math.min(2, devicePixelRatio || 1); st.w = Math.max(1, r.width); st.h = Math.max(1, r.height);
		for (const c of Object.values(canvases)) { c.width = Math.round(st.w * st.dpr); c.height = Math.round(st.h * st.dpr); }
		st._cbs.forEach(cb => cb(st));
	};
	new ResizeObserver(fit).observe(el);
	fit();
	return st;
}

/**
 * View transform from a world box (y up) to a stage (CSS px, y down), letterboxed with padding.
 * view.toPx([x,y]) -> [px,py]; view.toWorld(px,py) -> [x,y]; view.s = px per world unit.
 */
export function makeView(stage, box = [0, 0, 1, 1], pad = 12) {
	const v = {
		box, s: 1, ox: 0, oy: 0,
		fit() {
			const [x0, y0, x1, y1] = v.box;
			v.s = Math.min((stage.w - 2 * pad) / (x1 - x0), (stage.h - 2 * pad) / (y1 - y0));
			v.ox = (stage.w - v.s * (x1 - x0)) / 2 - v.s * x0;
			v.oy = (stage.h + v.s * (y1 - y0)) / 2 + v.s * y0;
		},
		toPx(p) { return [v.ox + v.s * p[0], v.oy - v.s * p[1]]; },
		toWorld(px, py) { return [(px - v.ox) / v.s, (v.oy - py) / v.s]; },
		/** world box covering the whole stage (for heat maps drawn to the full canvas) */
		stageBox() { const a = v.toWorld(0, stage.h), b = v.toWorld(stage.w, 0); return [a[0], a[1], b[0], b[1]]; },
	};
	v.fit(); stage.onResize(() => v.fit());
	return v;
}

/** Prepare a 2D context for CSS-pixel drawing and clear it. */
export function begin(ctx, stage) {
	ctx.setTransform(stage.dpr, 0, 0, stage.dpr, 0, 0);
	ctx.clearRect(0, 0, stage.w, stage.h);
	return ctx;
}

/** Closed loops (vertex index lists) traced from a cage's directed segments (works after slits and splits). */
export function cageLoops(cage) {
	const from = new Map(); cage.segs.forEach(([a], f) => { if (!from.has(a)) from.set(a, []); from.get(a).push(f); });
	const used = new Uint8Array(cage.segs.length), loops = [];
	for (let f0 = 0; f0 < cage.segs.length; f0++) {
		if (used[f0]) continue;
		const loop = []; let f = f0;
		while (f !== undefined && !used[f]) {
			used[f] = 1; loop.push(cage.segs[f][0]);
			const nx = (from.get(cage.segs[f][1]) || []).find(g => !used[g]); f = nx;
		}
		if (loop.length > 2) loops.push(loop);
	}
	return loops;
}

/** Grey cage interior (paper figures). */
export function drawDomain(ctx, view, cage, { fill = C.domain } = {}) {
	ctx.fillStyle = fill; ctx.beginPath();
	for (const loop of cageLoops(cage)) loop.forEach((v, i) => { const p = view.toPx(cage.verts[v]); i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
	ctx.fill('evenodd');
}

/** Cage in the paper's style: grey outline + small vertex dots (draw drawDomain first for the grey interior). opts: {lw, dot, color, highlight: vertex id, segColor: f -> color|null} */
export function drawCage(ctx, view, cage, { lw = 2.2, dot = 2.9, color = C.cage, highlight = -1, segColor = null, dots = true } = {}) {
	ctx.lineCap = 'round'; ctx.lineJoin = 'round';
	cage.segs.forEach(([i, j], f) => {
		const a = view.toPx(cage.verts[i]), b = view.toPx(cage.verts[j]);
		ctx.strokeStyle = (segColor && segColor(f)) || color; ctx.lineWidth = (segColor && segColor(f)) ? lw + 1.5 : lw;
		ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
	});
	if (!dots) return;
	const used = new Set(cage.segs.flat());
	for (const i of used) {
		const p = view.toPx(cage.verts[i]);
		ctx.fillStyle = i === highlight ? C.ink : color; ctx.beginPath(); ctx.arc(p[0], p[1], i === highlight ? dot * 2 : dot, 0, 7); ctx.fill();
		if (i === highlight) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke(); }
	}
}

/** Walk sphere in the paper's style: flat translucent fill + coloured outline. `style` is a token from loadSprites()
 *  ({kind}) or a kind string: 'walk' (cyan), 'hit' (red), 'resume' (yellow). alpha scales both (default 0.55). */
export function drawSphere(ctx, view, c, r, style, { alpha = 0.55, ring = null, lw = 1.2 } = {}) {
	const p = view.toPx(c), R = r * view.s;
	if (!(R > 0.3)) return;
	const [fill, stroke] = SPHERE_STYLE[(style && style.kind) || style] || SPHERE_STYLE.walk;
	ctx.save();
	ctx.beginPath(); ctx.arc(p[0], p[1], R, 0, 7);
	ctx.globalAlpha = Math.min(1, alpha * 1.5); ctx.fillStyle = fill; ctx.fill();
	ctx.globalAlpha = Math.min(1, alpha * 2.2); ctx.strokeStyle = ring || stroke; ctx.lineWidth = lw; ctx.stroke();
	ctx.restore();
}

/** Polyline of a walk's sphere centres (+ landing point). */
export function drawPath(ctx, view, spheres, land, { color = C.ink, lw = 1.2, dot = 2 } = {}) {
	ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw;
	ctx.beginPath();
	spheres.forEach((s, i) => { const p = view.toPx(s.c); i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]); });
	if (land) { const p = view.toPx(land.x); ctx.lineTo(p[0], p[1]); }
	ctx.stroke();
	for (const s of spheres) { const p = view.toPx(s.c); ctx.beginPath(); ctx.arc(p[0], p[1], dot, 0, 7); ctx.fill(); }
}

/** Boundary edges [[a,b]] of a triangle list (edges used by exactly one triangle). Cache it per mesh. */
export function meshBoundary(tris) {
	const m = new Map();
	for (const t of tris) for (let k = 0; k < 3; k++) {
		const a = t[k], b = t[(k + 1) % 3], key = a < b ? a + ',' + b : b + ',' + a;
		m.set(key, m.has(key) ? null : [a, b]);
	}
	return [...m.values()].filter(Boolean);
}

/** Boundary edges chained into closed vertex loops (cached per boundary array). */
const loopCache = new WeakMap();
export function boundaryLoops(boundary) {
	if (loopCache.has(boundary)) return loopCache.get(boundary);
	const adj = new Map();
	for (const [a, b] of boundary) { (adj.get(a) || adj.set(a, []).get(a)).push(b); (adj.get(b) || adj.set(b, []).get(b)).push(a); }
	const seen = new Set(), loops = [];
	for (const [a0] of boundary) {
		if (seen.has(a0)) continue;
		const loop = [a0]; seen.add(a0);
		let prev = -1, cur = a0;
		for (;;) {
			const nx = (adj.get(cur) || []).find(v => v !== prev && !seen.has(v));
			if (nx === undefined) break;
			loop.push(nx); seen.add(nx); prev = cur; cur = nx;
		}
		if (loop.length > 2) loops.push(loop);
	}
	loopCache.set(boundary, loops);
	return loops;
}

/** Smooth closed path through a loop of px points (quadratic curves through edge midpoints). */
function smoothLoop(ctx, P) {
	const n = P.length, mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
	let m = mid(P[n - 1], P[0]); ctx.moveTo(m[0], m[1]);
	for (let i = 0; i < n; i++) { const q = P[i]; m = mid(q, P[(i + 1) % n]); ctx.quadraticCurveTo(q[0], q[1], m[0], m[1]); }
	ctx.closePath();
}

/** Embedded shape in the paper's style: flat fill, thick black outline, no wireframe or points. The outline (and the
 *  fill) is a smooth curve through the deformed boundary vertices, so the whole silhouette reads, not the polygon.
 *  verts: [[x,y]] (already deformed), tris: [[a,b,c]], boundary: meshBoundary(tris) (pass it to avoid recomputing). */
export function drawMesh(ctx, view, verts, tris, { fill = C.star, outline = C.ink, lw = 2.8, boundary = null } = {}) {
	const loops = boundaryLoops(boundary || meshBoundary(tris)).map(l => l.map(v => view.toPx(verts[v])));
	ctx.lineJoin = 'round'; ctx.lineCap = 'round';
	ctx.beginPath(); for (const L of loops) smoothLoop(ctx, L);
	ctx.fillStyle = fill; ctx.fill('evenodd');
	if (!outline) return;
	ctx.strokeStyle = outline; ctx.lineWidth = lw; ctx.stroke();
}

/** Pointer helper on an element: handlers get world coordinates. Returns detach(). */
export function onPointer(el, view, { down, move, up, hover } = {}) {
	let dragging = false;
	const w = e => { const r = el.getBoundingClientRect(); return view.toWorld(e.clientX - r.left, e.clientY - r.top); };
	const d = e => { dragging = true; el.setPointerCapture(e.pointerId); down?.(w(e), e); };
	const m = e => { if (dragging) move?.(w(e), e); else hover?.(w(e), e); };
	const u = e => { if (dragging) { dragging = false; up?.(w(e), e); } };
	el.addEventListener('pointerdown', d); el.addEventListener('pointermove', m);
	el.addEventListener('pointerup', u); el.addEventListener('pointercancel', u);
	el.style.touchAction = 'none';
	return () => { el.removeEventListener('pointerdown', d); el.removeEventListener('pointermove', m); el.removeEventListener('pointerup', u); el.removeEventListener('pointercancel', u); };
}

/** Animation loop that runs only while `running()`; call loop.start()/stop(). tick(dt, t). */
export function makeLoop(tick) {
	let id = 0, last = 0, on = false;
	const f = t => { if (!on) return; const dt = last ? Math.min(0.05, (t - last) / 1000) : 0; last = t; tick(dt, t / 1000); id = requestAnimationFrame(f); };
	return { start() { if (!on) { on = true; last = 0; id = requestAnimationFrame(f); } }, stop() { on = false; cancelAnimationFrame(id); }, get running() { return on; } };
}

// ---------------------------------------------------------------- controls (class names styled in css/site.css)
/** Row of controls under the stage. */
export function controls(parent) { const el = h('div', { class: 'controls' }); parent.append(el); return el; }
/** Pill button. */
export function button(parent, label, onclick, { primary = false } = {}) {
	const b = h('button', { class: 'chip' + (primary ? ' chip-primary' : ''), type: 'button', onclick }, label); parent.append(b); return b;
}
/** Segmented toggle: options [{value, label}], returns {el, value, set(v)}. */
export function segmented(parent, options, value, onchange) {
	const el = h('div', { class: 'seg', role: 'group' });
	const s = { el, value, set(v) { s.value = v; [...el.children].forEach(b => b.setAttribute('aria-pressed', b.dataset.v === String(v))); } };
	for (const o of options) el.append(h('button', { type: 'button', 'data-v': String(o.value), onclick: () => { s.set(o.value); onchange(o.value); } }, o.label));
	s.set(value); parent.append(el); return s;
}
/** Labelled range slider: returns the input. */
export function slider(parent, label, { min = 0, max = 1, step = 0.01, value = 0, oninput } = {}) {
	const inp = h('input', { type: 'range', min, max, step, value, 'aria-label': label });
	inp.addEventListener('input', () => oninput?.(+inp.value));
	parent.append(h('label', { class: 'slider' }, h('span', {}, label), inp)); return inp;
}
/** Big number readout: returns {el, set(text)}. */
export function stat(parent, label, { color = null } = {}) {
	const v = h('b', {}, '–');
	const el = h('div', { class: 'stat' }, v, h('span', {}, label));
	if (color) v.style.color = color;
	parent.append(el); return { el, set(t) { v.textContent = t; } };
}
/** Legend: items [{color, label}] */
export function legend(parent, items) {
	const el = h('div', { class: 'legend' }, items.map(i => h('span', {}, h('i', { style: `background:${i.color}` }), i.label)));
	parent.append(el); return el;
}
/** Small hint text over the stage (fades out after first interaction: call hint.hide()). */
export function hint(stage, text) {
	const el = h('div', { class: 'hint' }, text); stage.el.append(el);
	return { el, hide() { el.classList.add('gone'); }, set(t) { el.textContent = t; } };
}

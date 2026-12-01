// Core 2D walk on spheres (CPU). Faithful port of cagecut/wos (funcs2d.py, kernels.py, update.py)
// and the slit model of cagecut/cut/topology2d.py, simplified for the browser.
//
// World coordinates: the unit box [0,1]^2, y up. A cage is a list of vertices and directed segments
// [ia, ib]; closed loops are CCW, so the interior is on the LEFT of every segment.
// A walk is seeded by (seed, k): replaying it with the same seed retraces it exactly (paper Sec. 4.2).

export const EPS = 1e-3;        // stopping distance (unit box)
export const MAX_STEPS = 256;   // as in the paper's experiments
const TIE = 1e-6; // matches gpu-wos.js closestSeg (float32 needs a window this wide for coincident slit lips)

// ---------------------------------------------------------------- RNG (PCG hash, same as gpu-wos.js)
export function pcg(v) {
	let state = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
	const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
	return ((word >>> 22) ^ word) >>> 0;
}
/** Deterministic stream for walk k of a point with the given seed. next() -> [0,1). */
export function makeRng(seed, k) {
	let s = pcg((seed >>> 0) ^ pcg(k >>> 0));
	return { next() { s = pcg(s); return s / 4294967296; } };
}

// ---------------------------------------------------------------- cage
export class Cage2D {
	/** verts: [[x,y],...]; segs: [[ia,ib],...] (directed, interior on the left). */
	constructor(verts, segs) {
		this.verts = verts.map(v => [v[0], v[1]]);
		this.segs = segs.map(s => [s[0], s[1]]);
	}
	/** Closed CCW polygon from a vertex list. */
	static fromLoop(pts) {
		const n = pts.length;
		const segs = [];
		for (let i = 0; i < n; i++) segs.push([i, (i + 1) % n]);
		const c = new Cage2D(pts, segs);
		if (c.signedArea() < 0) return Cage2D.fromLoop(pts.slice().reverse());
		return c;
	}
	/** Several loops as stored in assets/data/*2d.json ("loops": outer CCW, holes CW). */
	static fromLoops(loops) {
		const verts = [], segs = [];
		for (const loop of loops) {
			const b = verts.length, n = loop.length;
			loop.forEach(p => verts.push([p[0], p[1]]));
			for (let i = 0; i < n; i++) segs.push([b + i, b + (i + 1) % n]);
		}
		return new Cage2D(verts, segs);
	}
	clone() { return new Cage2D(this.verts, this.segs); }
	signedArea() {
		let a = 0;
		for (const [i, j] of this.segs) { const p = this.verts[i], q = this.verts[j]; a += p[0] * q[1] - q[0] * p[1]; }
		return a / 2;
	}
	segAB(f) { const s = this.segs[f]; return [this.verts[s[0]], this.verts[s[1]]]; }

	/** Distance from p to segment f: {d, x (closest point), t (param on a->b), s (signed, <0 = interior side)}. */
	segDist(f, p) {
		const [a, b] = this.segAB(f);
		const ex = b[0] - a[0], ey = b[1] - a[1];
		const ee = ex * ex + ey * ey;
		let t = ee > 0 ? ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / ee : 0;
		t = Math.min(1, Math.max(0, t));
		const x = [a[0] + t * ex, a[1] + t * ey];
		const dx = p[0] - x[0], dy = p[1] - x[1];
		const s = (ex * (p[1] - a[1]) - ey * (p[0] - a[0])) >= 0 ? -1 : 1; // left of a->b = interior
		return { d: Math.hypot(dx, dy), x, t, s };
	}

	/** Exact closest segment. Ties (coincident slit sides) prefer the segment p is on the interior side of,
	 *  then the lower id (as closest_face2 / scan_tie2). Returns {d, f, x, t}. */
	closest(p) {
		let best = null, bf = -1;
		for (let f = 0; f < this.segs.length; f++) {
			const r = this.segDist(f, p);
			if (!best || r.d < best.d - TIE) { best = r; bf = f; }
			else if (Math.abs(r.d - best.d) <= TIE && r.s < 0 && best.s >= 0) { best = r; bf = f; }
		}
		return { d: best.d, f: bf, x: best.x, t: best.t };
	}

	/** Point in cage (winding number; slit pairs cancel). */
	contains(p) {
		let w = 0;
		for (const [i, j] of this.segs) {
			const a = this.verts[i], b = this.verts[j];
			if (a[1] <= p[1]) { if (b[1] > p[1] && cross(a, b, p) > 0) w++; }
			else if (b[1] <= p[1] && cross(a, b, p) < 0) w--;
		}
		return w !== 0;
	}

	/** Boundary value of a landing: linear interpolation along the segment. -> [[ia, wa], [ib, wb]] */
	boundaryValue(land) {
		const s = this.segs[land.f];
		return [[s[0], 1 - land.t], [s[1], land.t]];
	}
}
function cross(a, b, p) { return (b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1]); }

// ---------------------------------------------------------------- bounding volumes
const S2 = Math.SQRT1_2;
/** 8-DOP axes: x, y and the two diagonals (KDOP8_AXES in funcs2d.py). AABB = first two. */
export const KDOP8_AXES = [[1, 0], [0, 1], [S2, S2], [S2, -S2]];
export const AABB_AXES = [[1, 0], [0, 1]];

/** Bounding volume {axes, lo, hi} of a list of spheres [{c:[x,y], r}]. */
export function boundSpheres(spheres, axes = KDOP8_AXES) {
	const lo = axes.map(() => Infinity), hi = axes.map(() => -Infinity);
	for (const { c, r } of spheres) {
		axes.forEach((ax, a) => {
			const q = ax[0] * c[0] + ax[1] * c[1];
			lo[a] = Math.min(lo[a], q - r); hi[a] = Math.max(hi[a], q + r);
		});
	}
	return { axes, lo, hi };
}

/** Conservative test: does the bounding volume overlap segment a-b? Separating axes: the BV axes, then the
 *  segment's line against the box of the first two axes (check_kernel in kernels.py). */
export function bvHitsSegment(bv, a, b, inflate = 0) {
	const { axes, lo, hi } = bv;
	for (let k = 0; k < axes.length; k++) {
		const ax = axes[k];
		const qa = ax[0] * a[0] + ax[1] * a[1], qb = ax[0] * b[0] + ax[1] * b[1];
		if (hi[k] < Math.min(qa, qb) - inflate || lo[k] > Math.max(qa, qb) + inflate) return false;
	}
	let nx = b[1] - a[1], ny = -(b[0] - a[0]);
	const ln = Math.hypot(nx, ny);
	if (ln < 1e-30) return true;
	nx /= ln; ny /= ln;
	const off = nx * a[0] + ny * a[1];
	const cen = nx * 0.5 * (lo[0] + hi[0]) + ny * 0.5 * (lo[1] + hi[1]);
	const rad = Math.abs(nx) * 0.5 * (hi[0] - lo[0]) + Math.abs(ny) * 0.5 * (hi[1] - lo[1]);
	if (cen - rad > off + inflate || cen + rad < off - inflate) return false;
	return true;
}

/** Exact test: does sphere (c, r) intersect segment a-b? */
export function sphereHitsSegment(c, r, a, b) {
	const ex = b[0] - a[0], ey = b[1] - a[1];
	const ee = ex * ex + ey * ey;
	let t = ee > 0 ? ((c[0] - a[0]) * ex + (c[1] - a[1]) * ey) / ee : 0;
	t = Math.min(1, Math.max(0, t));
	return Math.hypot(c[0] - a[0] - t * ex, c[1] - a[1] - t * ey) < r;
}

// ---------------------------------------------------------------- walks
/**
 * One walk from p on the cage, seeded by (seed, k). Returns
 *   { spheres: [{c, r}], land: {f, x, t} | null, kdop, aabb }
 * spheres are every step's empty sphere (centre, radius = distance to the boundary).
 */
export function walk(cage, p, seed, k, { eps = EPS, maxSteps = MAX_STEPS } = {}) {
	const rng = makeRng(seed, k);
	let q = [p[0], p[1]];
	const spheres = [];
	let land = null;
	for (let step = 0; step < maxSteps; step++) {
		const c = cage.closest(q);
		spheres.push({ c: q, r: c.d });
		if (c.d < eps) { land = { f: c.f, x: c.x, t: c.t }; break; }
		const th = 2 * Math.PI * rng.next();
		q = [q[0] + c.d * Math.cos(th), q[1] + c.d * Math.sin(th)];
	}
	return { spheres, land, kdop: boundSpheres(spheres, KDOP8_AXES), aabb: boundSpheres(spheres, AABB_AXES) };
}

/** First step whose sphere intersects segment a-b (-1: none). Used to show where a replay diverges. */
export function firstHitStep(w, a, b) {
	for (let i = 0; i < w.spheres.length; i++) if (sphereHitsSegment(w.spheres[i].c, w.spheres[i].r, a, b)) return i;
	return -1;
}

/** Monte Carlo harmonic coordinates at p: Float64Array(nVerts) (Eq. 3: mean of boundary values). */
export function coordinates(cage, p, nWalks, seed = 1) {
	const w = new Float64Array(cage.verts.length);
	let n = 0;
	for (let k = 0; k < nWalks; k++) {
		const r = walk(cage, p, seed, k);
		if (!r.land) continue;
		for (const [v, val] of cage.boundaryValue(r.land)) w[v] += val;
		n++;
	}
	if (n) for (let i = 0; i < w.length; i++) w[i] /= n;
	return w;
}

/** Hash for per-point seeds (point_seeds in walkset.py, 32-bit). */
export function pointSeed(seed, uid) { return pcg(pcg(uid >>> 0) ^ (seed >>> 0)) | 0; }

// ---------------------------------------------------------------- 2D cutting (slit model of topology2d.py)
/**
 * Cut a straight slit into a closed cage: the knife enters segment `f` at parameter `alpha` and its tip is at
 * `tip`. Segment ids 0..n-1 are kept (f becomes [a,E]); appended: n = [E,T], n+1 = [T,E'], n+2 = [E',b].
 * E and E' coincide (the two lips of the slit); new vertices are appended (E, T, E').
 * Returns { cage, entry, ids: {lipA: n, lipB: n+1, rest: n+2}, verts: {E, T, E2} }.
 */
export function slitCage(base, f, alpha, tip) {
	const c = base.clone();
	const [ia, ib] = c.segs[f];
	const a = c.verts[ia], b = c.verts[ib];
	const E = [a[0] + alpha * (b[0] - a[0]), a[1] + alpha * (b[1] - a[1])];
	const iE = c.verts.push(E) - 1, iT = c.verts.push([tip[0], tip[1]]) - 1, iE2 = c.verts.push([E[0], E[1]]) - 1;
	const n = c.segs.length;
	c.segs[f] = [ia, iE];
	c.segs.push([iE, iT], [iT, iE2], [iE2, ib]);
	return { cage: c, entry: E, ids: { lipA: n, lipB: n + 1, rest: n + 2 }, verts: { E: iE, T: iT, E2: iE2 } };
}

/**
 * Classify a stored walk after a cut step (check_kernel in kernels.py):
 *   'rewalk' if its bounding volume meets the new cut piece a-b,
 *   'onface' if it landed on a modified segment (only its on-face coordinate changes),
 *   'reuse'  otherwise.
 * modified: Set of old segment ids changed by the step.
 */
export function classify(w, newA, newB, modified, useKdop = true) {
	const bv = useKdop ? w.kdop : w.aabb;
	if (bvHitsSegment(bv, newA, newB)) return 'rewalk';
	if (w.land && modified.has(w.land.f)) return 'onface';
	return 'reuse';
}

/** On-face update: re-find the landing segment among candidates (nearest; ties -> lowest id) and its new t. */
export function onFaceUpdate(cage, land, candidates) {
	let best = null;
	for (const f of candidates) {
		const r = cage.segDist(f, land.x);
		if (!best || r.d < best.d - TIE) best = { d: r.d, f, x: land.x, t: r.t };
	}
	return best ? { f: best.f, x: best.x, t: best.t } : land;
}

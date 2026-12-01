// Knife helpers shared by m3-reuse and m5-rewalk: aim a straight slit cut by a drag, and draw it.
import { C } from '../core/ui.js';

/** Crossings of the line A + s*d (d unit) with the cage segments, sorted by s.
 *  enter: the line goes from outside to inside (interior is on the left of every segment). */
export function crossings(cage, A, d) {
	const out = [];
	cage.segs.forEach(([i, j], f) => {
		const a = cage.verts[i], b = cage.verts[j];
		const ex = b[0] - a[0], ey = b[1] - a[1];
		const den = d[0] * ey - d[1] * ex;
		if (Math.abs(den) < 1e-12) return;
		const wx = a[0] - A[0], wy = a[1] - A[1];
		const s = (wx * ey - wy * ex) / den, u = (wx * d[1] - wy * d[0]) / den;
		if (u < 0 || u > 1) return;
		out.push({ s, u, f, enter: (-d[0] * ey + d[1] * ex) > 0 });
	});
	return out.sort((p, q) => p.s - q.s);
}

/**
 * Plan a straight slit from a drag A -> B: the knife enters the cage at the last entering crossing before B
 * (or the first one after A) and runs along A->B, stopping short of the far side.
 * Returns { f, alpha, E, d, len } (entry segment f at parameter alpha, entry point E, unit direction d,
 * cut length len) or null.
 */
export function planCut(cage, A, B, { margin = 0.2, minLen = 0.05, ua = 0.06 } = {}) {
	const dx = B[0] - A[0], dy = B[1] - A[1], L = Math.hypot(dx, dy);
	if (L < 1e-6) return null;
	const d = [dx / L, dy / L];
	const ent = crossings(cage, A, d).filter(c => c.enter);
	const e = ent.filter(c => c.s <= L).pop() || ent.find(c => c.s > 0);
	if (!e) return null;
	const alpha = Math.min(1 - ua, Math.max(ua, e.u));
	const [ia, ib] = cage.segs[e.f], a = cage.verts[ia], b = cage.verts[ib];
	const E = [a[0] + alpha * (b[0] - a[0]), a[1] + alpha * (b[1] - a[1])];
	// the slit must head into the interior
	if (-d[0] * (b[1] - a[1]) + d[1] * (b[0] - a[0]) <= 0) return null;
	const ex = crossings(cage, E, d).find(c => c.s > 1e-7 && c.f !== e.f);
	if (!ex) return null;
	const len = ex.s * (1 - margin);
	if (len < minLen) return null;
	return { f: e.f, alpha, E, d, len };
}

/** Point at distance s along the planned cut. */
export const cutAt = (plan, s) => [plan.E[0] + plan.d[0] * s, plan.E[1] + plan.d[1] * s];

/** Red slit from E to tip; the newest piece (from -> tip) drawn heavier with a soft glow.
 *  past: colour for the part cut in earlier steps (E -> from), e.g. green for the modified faces; default red. */
export function drawCut(ctx, view, E, tip, { from = null, glow = 1, past = null } = {}) {
	const p = view.toPx(E), q = view.toPx(tip);
	ctx.save(); ctx.lineCap = 'round';
	ctx.strokeStyle = C.purple; ctx.lineWidth = 3.2;
	ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
	if (from && past) {
		const m = view.toPx(from);
		ctx.strokeStyle = past; ctx.lineWidth = 4;
		ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(m[0], m[1]); ctx.stroke();
		ctx.strokeStyle = C.purple;
	}
	if (from && glow > 0) {
		const m = view.toPx(from);
		ctx.globalAlpha = 0.28 * glow; ctx.lineWidth = 14;
		ctx.beginPath(); ctx.moveTo(m[0], m[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
		ctx.globalAlpha = 1; ctx.lineWidth = 5.5;
		ctx.beginPath(); ctx.moveTo(m[0], m[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
	}
	ctx.globalAlpha = 1; ctx.fillStyle = '#fff'; ctx.lineWidth = 2.2;
	ctx.beginPath(); ctx.arc(q[0], q[1], 4.2, 0, 7); ctx.fill(); ctx.stroke();
	ctx.restore();
}

/** Dashed preview of a planned cut (and of the raw drag line). */
export function drawPlan(ctx, view, plan, A = null, B = null) {
	ctx.save(); ctx.lineCap = 'round';
	if (A && B) {
		const a = view.toPx(A), b = view.toPx(B);
		ctx.strokeStyle = 'rgba(17,17,17,.25)'; ctx.lineWidth = 1.5; ctx.setLineDash([3, 5]);
		ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
	}
	if (plan) {
		const p = view.toPx(plan.E), q = view.toPx(cutAt(plan, plan.len));
		ctx.strokeStyle = C.purple; ctx.globalAlpha = 0.75; ctx.lineWidth = 3; ctx.setLineDash([7, 6]);
		ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
		ctx.setLineDash([]); ctx.globalAlpha = 1; ctx.fillStyle = C.purple;
		ctx.beginPath(); ctx.arc(p[0], p[1], 4, 0, 7); ctx.fill();
	}
	ctx.restore();
}

export const ease = t => (t <= 0 ? 0 : t >= 1 ? 1 : 1 - Math.pow(1 - t, 3));
export const easeIO = t => (t <= 0 ? 0 : t >= 1 ? 1 : t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

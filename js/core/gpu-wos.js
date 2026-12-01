// Many walks in parallel on the GPU (WebGL2 fragment shaders), with a CPU fallback through wos2d.js.
// One fragment = one walk (runWalks) or one pixel's batch of walks (heat map). Same PCG stream as wos2d.js,
// so a walk replayed on the same backend with the same (seed, k) retraces itself exactly.
import { Cage2D, walk, EPS, MAX_STEPS } from './wos2d.js';

export const MAX_SEGS = 160;

const GLSL_COMMON = `#version 300 es
precision highp float; precision highp int;
#define MAXS ${MAX_SEGS}
uniform vec4 uSeg[MAXS];   // a.xy, b.xy
uniform int uNSeg;
uniform float uEps;
uniform int uMaxSteps;
uint pcg(uint v){ uint s = v*747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
// closest segment: returns (d, f, t); ties prefer the interior side (left of a->b), then the lower id
vec3 closestSeg(vec2 p){
	float bd = 1e30; int bf = -1; float bt = 0.0; float bs = 1.0;
	for (int f = 0; f < MAXS; f++) {
		if (f >= uNSeg) break;
		vec4 s = uSeg[f]; vec2 a = s.xy, e = s.zw - s.xy;
		float ee = dot(e, e);
		float t = ee > 0.0 ? clamp(dot(p - a, e) / ee, 0.0, 1.0) : 0.0;
		float d = length(p - (a + t * e));
		float sg = (e.x * (p.y - a.y) - e.y * (p.x - a.x)) >= 0.0 ? -1.0 : 1.0;
		// tie window 1e-6 (as TIE in wos2d.js): float32 rounding must not split coincident slit lips
		if (d < bd - 1e-6 || (abs(d - bd) <= 1e-6 && sg < 0.0 && bs >= 0.0)) { bd = d; bf = f; bt = t; bs = sg; }
	}
	return vec3(bd, float(bf), bt);
}
bool insideCage(vec2 p){
	int w = 0;
	for (int f = 0; f < MAXS; f++) {
		if (f >= uNSeg) break;
		vec4 s = uSeg[f]; vec2 a = s.xy, b = s.zw;
		float c = (b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y);
		if (a.y <= p.y) { if (b.y > p.y && c > 0.0) w++; }
		else if (b.y <= p.y && c < 0.0) w--;
	}
	return w != 0;
}
const float S2 = 0.70710678;
vec4 kproj(vec2 p){ return vec4(p.x, p.y, (p.x + p.y) * S2, (p.x - p.y) * S2); }
`;

const VS = `#version 300 es
in vec2 aPos; void main(){ gl_Position = vec4(aPos, 0.0, 1.0); }`;

// walk shader: fragment (k, i) = walk k of point i. Outputs landing (f, t, x, y) and the 8-DOP (lo, hi)
const FS_WALK = GLSL_COMMON + `
uniform sampler2D uPts;     // RGBA32F: (x, y, seed bits, -)
layout(location=0) out vec4 oLand;
layout(location=1) out vec4 oLo;
layout(location=2) out vec4 oHi;
layout(location=3) out vec4 oInfo;
void main(){
	ivec2 ij = ivec2(gl_FragCoord.xy);
	vec4 P = texelFetch(uPts, ivec2(ij.y, 0), 0);
	uint seed = floatBitsToUint(P.z);
	uint k = uint(ij.x);
	uint rng = pcg(seed ^ pcg(k));
	vec2 p = P.xy;
	vec4 lo = vec4(1e30), hi = vec4(-1e30);
	oLand = vec4(-1.0, 0.0, 0.0, 0.0);
	int steps = 0;
	for (int i = 0; i < 1024; i++) {
		if (i >= uMaxSteps) break;
		vec3 c = closestSeg(p);
		vec4 pp = kproj(p);
		lo = min(lo, pp - c.x); hi = max(hi, pp + c.x);
		steps = i + 1;
		if (c.x < uEps) {
			vec4 s = uSeg[int(c.y)];
			oLand = vec4(c.y, c.z, mix(s.xy, s.zw, c.z));
			break;
		}
		rng = pcg(rng);
		float th = 6.28318530718 * (float(rng) / 4294967296.0);
		p += c.x * vec2(cos(th), sin(th));
	}
	oLo = lo; oHi = hi; oInfo = vec4(float(steps), 0.0, 0.0, 0.0);
}`;

// heat map accumulation: per pixel, a batch of walks; adds (sum of weight of uVert, landed count)
const FS_HEAT = GLSL_COMMON + `
uniform ivec2 uSid[MAXS];   // vertex ids of each segment
uniform int uVert;
uniform vec4 uView;         // x0, y0, x1, y1 (world box of the texture)
uniform vec2 uRes;
uniform int uFrame;
uniform int uBatch;
uniform sampler2D uPrev;
out vec4 o;
void main(){
	ivec2 ij = ivec2(gl_FragCoord.xy);
	vec4 prev = texelFetch(uPrev, ij, 0);
	vec2 p = mix(uView.xy, uView.zw, (vec2(ij) + 0.5) / uRes);
	if (!insideCage(p)) { o = vec4(0.0, 0.0, 0.0, -1.0); return; }
	float acc = 0.0, n = 0.0;
	uint seed = pcg(uint(ij.x) * 7919u + uint(ij.y) * 104729u + 17u);
	for (int b = 0; b < 64; b++) {
		if (b >= uBatch) break;
		uint rng = pcg(seed ^ pcg(uint(uFrame * uBatch + b)));
		vec2 q = p;
		for (int i = 0; i < 1024; i++) {
			if (i >= uMaxSteps) break;
			vec3 c = closestSeg(q);
			if (c.x < uEps) {
				ivec2 id = uSid[int(c.y)];
				float w = (id.x == uVert ? 1.0 - c.z : 0.0) + (id.y == uVert ? c.z : 0.0);
				acc += w; n += 1.0; break;
			}
			rng = pcg(rng);
			float th = 6.28318530718 * (float(rng) / 4294967296.0);
			q += c.x * vec2(cos(th), sin(th));
		}
	}
	o = vec4(prev.x + acc, prev.y + n, 0.0, 1.0);
}`;

// display: bilinear sample of the accumulation, colour map white -> teal with iso-lines every 0.1
const FS_SHOW = `#version 300 es
precision highp float;
uniform sampler2D uAcc; uniform vec2 uRes; uniform vec2 uCanvas; uniform float uLines;
out vec4 o;
vec2 val(ivec2 ij){ ij = clamp(ij, ivec2(0), ivec2(uRes) - 1); vec4 a = texelFetch(uAcc, ij, 0); return a.w < 0.0 ? vec2(0.0, 0.0) : vec2(a.y > 0.0 ? a.x / a.y : 0.0, 1.0); }
void main(){
	vec2 uv = gl_FragCoord.xy / uCanvas * uRes - 0.5;
	ivec2 i0 = ivec2(floor(uv)); vec2 f = uv - vec2(i0);
	// coverage: bilinear (sharp cage edge); value: masked Gaussian over the inside texels (weights are smooth,
	// Monte Carlo noise is not), sigma ~1.2 texels
	vec2 a = val(i0), b = val(i0 + ivec2(1,0)), c = val(i0 + ivec2(0,1)), d = val(i0 + ivec2(1,1));
	vec2 v = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
	if (v.y < 0.5) { o = vec4(0.0); return; }
	float sw = 0.0, sv = 0.0;
	for (int dy = -2; dy <= 3; dy++) for (int dx = -2; dx <= 3; dx++) {
		vec2 q = val(i0 + ivec2(dx, dy));
		vec2 r = vec2(float(dx), float(dy)) - f;
		float g = exp(-dot(r, r) / (2.0 * 1.44)) * q.y;
		sw += g; sv += g * q.x;
	}
	float w = clamp(sw > 0.0 ? sv / sw : 0.0, 0.0, 1.0);
	vec3 c0 = vec3(1.0), c1 = vec3(0.773, 0.937, 0.937), c2 = vec3(0.306, 0.749, 0.749), c3 = vec3(0.118, 0.420, 0.447); // white -> slide teal
	float wc = pow(w, 0.55); // most of a coordinate's mass is small: lift it so the falloff reads
	vec3 col = wc < 0.33 ? mix(c0, c1, wc / 0.33) : (wc < 0.66 ? mix(c1, c2, (wc - 0.33) / 0.33) : mix(c2, c3, (wc - 0.66) / 0.34));
	float l = w * 10.0; float g = fwidth(l);
	float iso = uLines * step(0.5, l) * step(l, 9.5) * (1.0 - smoothstep(0.0, 1.2 * g, abs(fract(l + 0.5) - 0.5)));
	col = mix(col, vec3(0.1, 0.12, 0.2), 0.35 * iso);
	o = vec4(col, 1.0) * smoothstep(0.5, 0.9, v.y);
}`;

// ---------------------------------------------------------------- GL helpers
function compile(gl, vs, fs) {
	const mk = (type, src) => {
		const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
		if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
		return s;
	};
	const p = gl.createProgram();
	gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
	gl.bindAttribLocation(p, 0, 'aPos'); gl.linkProgram(p);
	if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
	const loc = {}; const u = n => (loc[n] ??= gl.getUniformLocation(p, n));
	return { p, u };
}
function quad(gl) {
	const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
	const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
	gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
	gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
	return vao;
}
function ftex(gl, w, h, data = null) {
	const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
	gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
	for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
	return t;
}
function segArray(cage) {
	const n = cage.segs.length;
	if (n > MAX_SEGS) throw new Error(`cage has ${n} segments (max ${MAX_SEGS})`);
	const a = new Float32Array(MAX_SEGS * 4);
	cage.segs.forEach(([i, j], f) => { const p = cage.verts[i], q = cage.verts[j]; a.set([p[0], p[1], q[0], q[1]], 4 * f); });
	return a;
}
function setCommon(gl, prog, cage, eps, maxSteps) {
	gl.uniform4fv(prog.u('uSeg'), segArray(cage));
	gl.uniform1i(prog.u('uNSeg'), cage.segs.length);
	gl.uniform1f(prog.u('uEps'), eps);
	gl.uniform1i(prog.u('uMaxSteps'), maxSteps);
}
function getGL(canvas, opts = {}) {
	const gl = canvas.getContext('webgl2', { antialias: false, premultipliedAlpha: true, preserveDrawingBuffer: false, ...opts });
	if (!gl || !gl.getExtension('EXT_color_buffer_float')) return null;
	return gl;
}

// ---------------------------------------------------------------- runWalks (shared offscreen context)
let walker; // { gl, prog, vao } | null (no GPU) | undefined (not tried)
function initWalker() {
	if (walker !== undefined) return walker;
	walker = null;
	try {
		const cv = document.createElement('canvas'); cv.width = cv.height = 1;
		const gl = getGL(cv);
		if (gl) walker = { gl, prog: compile(gl, VS, FS_WALK), vao: quad(gl) };
	} catch (e) { console.warn('GPU walks unavailable, using the CPU:', e); walker = null; }
	return walker;
}
export function gpuAvailable() { return !!initWalker(); }

/**
 * Run nWalks walks from every point. Walk k of point i lives at index c = i * nWalks + k.
 * Returns { land: Float32Array(4C) (f, t, x, y; f = -1 if not landed), lo, hi: Float32Array(4C) (8-DOP intervals
 * on KDOP8_AXES), steps: Float32Array(C), backend: 'gpu' | 'cpu' }.
 * seeds: per point int seeds (default: point index + 1). Same seeds + same backend => identical walks.
 */
export function runWalks(cage, points, nWalks, { seeds = null, eps = EPS, maxSteps = MAX_STEPS, forceCPU = false } = {}) {
	const P = points.length, K = nWalks, C = P * K;
	const sd = i => (seeds ? seeds[i] : i + 1) | 0;
	const w = forceCPU ? null : initWalker();
	if (w) {
		const { gl, prog, vao } = w;
		const pts = new Float32Array(P * 4); const u32 = new Uint32Array(pts.buffer);
		points.forEach((p, i) => { pts[4 * i] = p[0]; pts[4 * i + 1] = p[1]; u32[4 * i + 2] = sd(i) >>> 0; });
		const tp = ftex(gl, P, 1, pts);
		const outs = [0, 1, 2, 3].map(() => ftex(gl, K, P));
		const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
		outs.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
		gl.drawBuffers([0, 1, 2, 3].map(i => gl.COLOR_ATTACHMENT0 + i));
		gl.viewport(0, 0, K, P);
		gl.useProgram(prog.p); gl.bindVertexArray(vao);
		setCommon(gl, prog, cage, eps, maxSteps);
		gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tp); gl.uniform1i(prog.u('uPts'), 0);
		gl.drawArrays(gl.TRIANGLES, 0, 3);
		const res = [0, 1, 2, 3].map(i => {
			gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
			const a = new Float32Array(C * 4); gl.readPixels(0, 0, K, P, gl.RGBA, gl.FLOAT, a); return a;
		});
		gl.deleteFramebuffer(fb); outs.forEach(t => gl.deleteTexture(t)); gl.deleteTexture(tp);
		const steps = new Float32Array(C); for (let c = 0; c < C; c++) steps[c] = res[3][4 * c];
		return { land: res[0], lo: res[1], hi: res[2], steps, backend: 'gpu' };
	}
	const land = new Float32Array(C * 4), lo = new Float32Array(C * 4), hi = new Float32Array(C * 4), steps = new Float32Array(C);
	for (let i = 0; i < P; i++) for (let k = 0; k < K; k++) {
		const c = i * K + k, r = walk(cage, points[i], sd(i), k, { eps, maxSteps });
		land.set(r.land ? [r.land.f, r.land.t, r.land.x[0], r.land.x[1]] : [-1, 0, 0, 0], 4 * c);
		lo.set(r.kdop.lo, 4 * c); hi.set(r.kdop.hi, 4 * c); steps[c] = r.spheres.length;
	}
	return { land, lo, hi, steps, backend: 'cpu' };
}

/** Harmonic coordinates of every point from runWalks output: Float32Array(P * nVerts), row i = point i. */
export function weightsFromLandings(cage, res, P, K) {
	const V = cage.verts.length, W = new Float32Array(P * V);
	for (let i = 0; i < P; i++) {
		let n = 0;
		for (let k = 0; k < K; k++) {
			const c = 4 * (i * K + k), f = res.land[c];
			if (f < 0) continue;
			const [a, b] = cage.segs[f], t = res.land[c + 1];
			W[i * V + a] += 1 - t; W[i * V + b] += t; n++;
		}
		if (n) for (let v = 0; v < V; v++) W[i * V + v] /= n;
	}
	return W;
}

// ---------------------------------------------------------------- heat map
/**
 * Progressive heat map of one cage vertex's harmonic coordinate, drawn into `canvas`
 * (sized by the caller in device pixels). WebGL2 when available, else a coarse CPU grid on a 2D context.
 * API: setCage(cage), setVertex(v), setView(x0,y0,x1,y1), reset(), step(batch) -> samples per pixel so far,
 *      draw(), setLines(bool), backend ('gpu'|'cpu'), destroy().
 */
export function createHeatmap(canvas, { res = 160 } = {}) {
	let gl = null;
	try { gl = getGL(canvas, { alpha: true }); } catch (e) { gl = null; }
	return gl ? gpuHeat(canvas, gl, res) : cpuHeat(canvas);
}

function gpuHeat(canvas, gl, res) {
	const heat = compile(gl, VS, FS_HEAT), show = compile(gl, VS, FS_SHOW), vao = quad(gl);
	let RW = res, RH = res, tex = [], fbs = [], cur = 0, frame = 0, samples = 0;
	let cage = null, vert = 0, view = [0, 0, 1, 1], lines = 1;
	const alloc = () => {
		tex.forEach(t => gl.deleteTexture(t)); fbs.forEach(f => gl.deleteFramebuffer(f));
		const aspect = (view[2] - view[0]) / (view[3] - view[1]);
		RW = Math.round(res * Math.max(1, aspect)); RH = Math.round(res / Math.min(1, aspect));
		tex = [ftex(gl, RW, RH), ftex(gl, RW, RH)];
		fbs = tex.map(t => { const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return f; });
		api.reset();
	};
	const api = {
		backend: 'gpu',
		setCage(c) { cage = c; api.reset(); },
		setVertex(v) { vert = v; api.reset(); },
		setView(x0, y0, x1, y1) { view = [x0, y0, x1, y1]; alloc(); },
		setLines(on) { lines = on ? 1 : 0; },
		reset() {
			frame = 0; samples = 0;
			fbs.forEach(f => { gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); });
		},
		step(batch = 4) {
			if (!cage) return samples;
			const src = cur, dst = 1 - cur;
			gl.bindFramebuffer(gl.FRAMEBUFFER, fbs[dst]); gl.viewport(0, 0, RW, RH);
			gl.useProgram(heat.p); gl.bindVertexArray(vao);
			setCommon(gl, heat, cage, EPS, MAX_STEPS);
			const sid = new Int32Array(MAX_SEGS * 2); cage.segs.forEach(([a, b], f) => { sid[2 * f] = a; sid[2 * f + 1] = b; });
			gl.uniform2iv(heat.u('uSid'), sid);
			gl.uniform1i(heat.u('uVert'), vert);
			gl.uniform4fv(heat.u('uView'), view);
			gl.uniform2f(heat.u('uRes'), RW, RH);
			gl.uniform1i(heat.u('uFrame'), frame); gl.uniform1i(heat.u('uBatch'), batch);
			gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex[src]); gl.uniform1i(heat.u('uPrev'), 0);
			gl.drawArrays(gl.TRIANGLES, 0, 3);
			cur = dst; frame++; samples += batch;
			return samples;
		},
		draw() {
			gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height);
			gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
			gl.useProgram(show.p); gl.bindVertexArray(vao);
			gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex[cur]); gl.uniform1i(show.u('uAcc'), 0);
			gl.uniform2f(show.u('uRes'), RW, RH); gl.uniform2f(show.u('uCanvas'), canvas.width, canvas.height);
			gl.uniform1f(show.u('uLines'), lines);
			gl.drawArrays(gl.TRIANGLES, 0, 3);
		},
		get samples() { return samples; },
		destroy() { gl.getExtension('WEBGL_lose_context')?.loseContext(); },
	};
	alloc();
	return api;
}

function cpuHeat(canvas) {
	const ctx = canvas.getContext('2d');
	const G = 56;
	let cage = null, vert = 0, view = [0, 0, 1, 1], acc, cnt, inside, frame = 0, samples = 0;
	const off = document.createElement('canvas'); off.width = off.height = G;
	const octx = off.getContext('2d'); const img = octx.createImageData(G, G);
	const ptAt = (i, j) => [view[0] + (i + 0.5) / G * (view[2] - view[0]), view[1] + (j + 0.5) / G * (view[3] - view[1])];
	const api = {
		backend: 'cpu',
		setCage(c) { cage = c; api.reset(); },
		setVertex(v) { vert = v; api.reset(); },
		setView(x0, y0, x1, y1) { view = [x0, y0, x1, y1]; api.reset(); },
		setLines() {},
		reset() {
			acc = new Float32Array(G * G); cnt = new Float32Array(G * G); inside = new Uint8Array(G * G); frame = 0; samples = 0;
			if (cage) for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) inside[j * G + i] = cage.contains(ptAt(i, j)) ? 1 : 0;
		},
		step(batch = 1) {
			if (!cage) return samples;
			const t0 = performance.now();
			for (let b = 0; b < batch && performance.now() - t0 < 12; b++) {
				for (let c = 0; c < G * G; c++) {
					if (!inside[c]) continue;
					const r = walk(cage, ptAt(c % G, (c / G) | 0), c + 1, frame);
					if (!r.land) continue;
					for (const [v, w] of cage.boundaryValue(r.land)) if (v === vert) acc[c] += w;
					cnt[c]++;
				}
				frame++; samples++;
			}
			return samples;
		},
		draw() {
			const lerp = (a, b, t) => a + (b - a) * t;
			const stops = [[255, 255, 255], [197, 239, 239], [78, 191, 191], [30, 107, 114]];
			for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
				const c = j * G + i, o = 4 * ((G - 1 - j) * G + i);
				if (!inside[c] || !cnt[c]) { img.data[o + 3] = 0; continue; }
				const w = Math.min(1, acc[c] / cnt[c]) * 3, s = Math.min(2, Math.floor(w)), t = w - s;
				for (let ch = 0; ch < 3; ch++) img.data[o + ch] = lerp(stops[s][ch], stops[s + 1][ch], t);
				img.data[o + 3] = 255;
			}
			octx.putImageData(img, 0, 0);
			ctx.clearRect(0, 0, canvas.width, canvas.height);
			ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
		},
		get samples() { return samples; },
		destroy() {},
	};
	return api;
}

export { Cage2D };

// Mandelbrot set with no fixed zoom limit.
// One point (the reference) is iterated in BigInt fixed point, as precisely as the depth needs.
// The GPU then follows only each pixel's tiny difference from it (perturbation, with rebasing),
// and below 2^-90 it keeps that difference as mantissa + exponent, so float32 never underflows.
{
  const $ = id => document.getElementById(id), cv = $('cv');
  const gl = cv.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });

  // ---------- numbers ----------
  const TW = 2048, TH = 64, CAP = TW * TH - 2;           // orbit texture; CAP = most iterations
  const START = { x: -.65, y: 0, E: Math.log2(1.4) };
  const BAIL = 1e4;
  const shl = (b, s) => s >= 0 ? b << BigInt(s) : b >> BigInt(-s);
  const toBig = (d, E, P) => { const f = Math.floor(E); return shl(BigInt(Math.round(d * 2 ** (E - f) * 2 ** 50)), P + f - 50); }; // d * 2^E, P fraction bits
  const toNum = (b, P, E) => { const f = Math.floor(E), s = P + f - 60; return s > 0 ? Number(b >> BigInt(s)) * 2 ** (f - E - 60) : Number(b) * 2 ** (-P - E); }; // b / 2^E

  // view: centre in fixed point, 2^E = half of the screen's shorter side
  let view, ver = 0;
  const home = () => { const P = 128; view = { x: toBig(START.x, 0, P), y: toBig(START.y, 0, P), P, E: START.E }; ver++; };
  const sync = () => {                                    // more bits as we go deeper
    const need = Math.ceil(-view.E) + 90;
    if (need > view.P) { const add = Math.ceil((need - view.P) / 64) * 64 + 64; view.x <<= BigInt(add); view.y <<= BigInt(add); view.P += add; }
  };
  const diff = (a, b, E) => {                             // (a - b) in units of 2^E
    const P = Math.max(a.P, b.P);
    return [toNum(shl(a.x, P - a.P) - shl(b.x, P - b.P), P, E), toNum(shl(a.y, P - a.P) - shl(b.y, P - b.P), P, E)];
  };

  // ---------- reference orbit ----------
  let ref = null;
  const newRef = (v, old) => {
    const f = n => new Float64Array(n), N = TW * TH, b = old || { z: new Float32Array(N * 4), T: f(N), ax: f(N), ay: f(N), ae: new Int32Array(N) };
    return { x: v.x, y: v.y, P: v.P, zx: 0n, zy: 0n, n: 0, done: false, sent: 0, z: b.z, T: b.T, ax: b.ax, ay: b.ay, ae: b.ae };
  };
  const small = (r) => {                                  // a value very near zero, as mantissa + exponent
    const a = r.zx < 0n ? -r.zx : r.zx, b = r.zy < 0n ? -r.zy : r.zy, m = a > b ? a : b;
    if (m === 0n) return [0, 0, 0];
    const e = m.toString(2).length - r.P;
    return [toNum(r.zx, r.P, e), toNum(r.zy, r.P, e), e];
  };
  const extend = (r, count, ms) => {                      // true when the orbit is long enough
    const end = performance.now() + ms, P = BigInt(r.P), sh = BigInt(r.P - 60), S = 2 ** -60;
    while (!r.done && r.n < count) {
      const n = r.n;
      let X = Number(r.zx >> sh) * S, Y = Number(r.zy >> sh) * S, m = [X, Y, 0], h = X * X + Y * Y, lz;
      if (h < 2 ** -80) { m = small(r); lz = m[2] + Math.log2(Math.hypot(m[0], m[1])); } else lz = Math.log2(h) / 2;
      r.z.set(m, n * 4);
      if (n === 0) { r.T[0] = Infinity; r.ae[0] = 0; }
      else {                                              // d z_n / d c, for skipping the linear part
        const px = n > 1 ? r.px : 0, py = n > 1 ? r.py : 0, a = r.ax[n - 1], b = r.ay[n - 1];
        let e = r.ae[n - 1], u = 2 * (px * a - py * b) + 2 ** -e, w = 2 * (px * b + py * a);
        const k = Math.max(Math.abs(u), Math.abs(w));
        if (k > 2 ** 40) { u *= 2 ** -40; w *= 2 ** -40; e += 40; } else if (k < 2 ** -40 && k > 0) { u *= 2 ** 40; w *= 2 ** 40; e -= 40; }
        r.ax[n] = u; r.ay[n] = w; r.ae[n] = e;
        r.T[n] = Math.min(r.T[n - 1], lz - e - Math.log2(Math.hypot(u, w) || 1e-300));
      }
      r.px = X; r.py = Y; r.n++;
      if (h > BAIL) { r.done = true; break; }
      const zx = (((r.zx + r.zy) * (r.zx - r.zy)) >> P) + r.x;
      r.zy = ((r.zx * r.zy) >> (P - 1n)) + r.y; r.zx = zx;
      if ((n & 63) === 63 && performance.now() > end) return false;
    }
    return true;
  };

  // ---------- shaders ----------
  const VS = `#version 300 es
  void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0,1);}`;
  const FS = deep => `#version 300 es
  precision highp float;precision highp int;precision highp sampler2D;
  uniform sampler2D orb;uniform int refN,maxI,skip,Ae,iE,probe;uniform vec2 A,off,res,jit,rc;uniform float unit;uniform vec3 pal[6],tone;
  out vec4 o;
  float p2(int e){return e<-126?0.:uintBitsToFloat(uint(min(e,127)+127)<<23);}
  vec2 mul(vec2 a,vec2 b){return vec2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
  void norm(inout vec2 w,inout int e){float m=max(abs(w.x),abs(w.y));if(m==0.){e=-1000000;return;}int k=int((floatBitsToUint(m)>>23)&255u)-127;w*=p2(-k);e+=k;}
  void add(vec2 a,int ae,vec2 b,int be,out vec2 s,out int e){if(ae>=be){s=a+b*p2(be-ae);e=ae;}else{s=b+a*p2(ae-be);e=be;}}
  void main(){
    vec2 dm=off+(gl_FragCoord.xy+jit-.5*res)*unit;
    vec2 dc=dm*p2(iE),dz=vec2(0),w=mul(A,dm);int e=Ae+iE,m=skip,n=skip;float r=0.;bool esc=false;
    vec2 c=rc+dc;float cx=c.x-.25,cy=c.y*c.y,q0=cx*cx+cy;   // surely inside the two big black shapes: no need to iterate
    if(q0*(q0+cx)<.25*cy-4.e-6||(c.x+1.)*(c.x+1.)+cy<.0625-4.e-6){o=probe==1?vec4(0):vec4(.012,.006,.05,1);return;}
    norm(w,e);bool plain=${deep ? 'e>-30' : 'true'};if(plain)dz=w*p2(e);
    for(;n<maxI;n++,m++){
      vec4 t=texelFetch(orb,ivec2(m&${TW - 1},m>>11),0);
      vec2 Z=t.z<0.?t.xy*p2(int(t.z)):t.xy;
      ${deep ? `if(!plain){
        if(dot(Z,Z)>${BAIL.toFixed(1)}){r=dot(Z,Z);esc=true;break;}
        vec2 Q=t.xy;int q=int(t.z);if(Q==vec2(0))q=-1000000;
        if(m==refN-1||q<-20){
          vec2 z;int ze;add(Q,q,w,e,z,ze);norm(z,ze);vec2 d=w;int de=e;norm(d,de);
          if(m==refN-1||ze<de||(ze==de&&dot(z,z)<dot(d,d))){w=z;e=ze;m=0;Q=vec2(0);q=-1000000;}
        }
        vec2 s;int se;add(2.*Q,q,w,e,s,se);
        w=mul(w,s);e+=se;norm(w,e);
        add(w,e,dm,iE,w,e);norm(w,e);
        if(e>-30){plain=true;dz=w*p2(e);}
        continue;
      }` : ''}
      vec2 z=Z+dz;r=dot(z,z);
      if(r>${BAIL.toFixed(1)}){esc=true;break;}
      if(m==refN-1||r<dot(dz,dz)){dz=z;m=0;Z=vec2(0);}
      dz=mul(dz,2.*Z+dz)+dc;
      ${deep ? 'if(dot(dz,dz)<8.e-22){plain=false;w=dz;e=0;norm(w,e);}' : ''}
    }
    if(probe==1){o=esc?vec4(float(n&255),float((n>>8)&255),float((n>>16)&255),255.)/255.:vec4(0);return;}
    if(!esc){o=vec4(.012,.006,.05,1);return;}
    float mu=max(0.,float(n)+1.-log2(log2(r)*.5)),t=tone.x*(sqrt(mu)-tone.y)+tone.z;
    float f=fract(t);int i=int(floor(mod(t,6.)));
    o=vec4(mix(pal[i],pal[(i+1)%6],f*f*(3.-2.*f)),1);
  }`;
  const SHOW = `#version 300 es
  precision highp float;uniform sampler2D tex;uniform vec2 res,d;uniform float k;out vec4 o;
  void main(){float h=.5*min(res.x,res.y);vec2 u=((gl_FragCoord.xy-.5*res)/h-d)/k*h/res+.5;
  if(u.x<0.||u.y<0.||u.x>1.||u.y>1.)discard;o=texture(tex,u);}`;

  const hex = s => s.split(' ').flatMap(c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16) / 255));
  const PALS = ['#0b1a6b #1fa8d8 #fff4d6 #ffb01f #d1306a #3b0f70', '#2b0a3d #c2185b #ff7a59 #ffe08a #38b6a8 #0f3a6b',
    '#04252b #0fa38a #d8f26b #fff9e0 #f2652f #5a0f2e', '#120a3a #5b2be0 #e85bf0 #fff #6be3ff #1450c8', '#0a0a0a #6b6b6b #fff #c9c9c9 #3a3a3a #e8e8e8']
    .map(s => new Float32Array(hex(s.replace('#fff #', '#ffffff #').replace(/#fff$/, '#ffffff'))));
  let pal = 0;

  let W, H, progs, orbTex, L;                             // L: layers {tex, fbo, w, h, view, ver, n}
  const compile = fs => {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, fs]]) {
      const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); gl.attachShader(p, h);
      if (!gl.getShaderParameter(h, gl.COMPILE_STATUS) && !gl.isContextLost()) throw Error(gl.getShaderInfoLog(h));
    }
    gl.linkProgram(p);
    const u = {}, c = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) || 0;
    for (let i = 0; i < c; i++) { const n = gl.getActiveUniform(p, i).name.replace('[0]', ''); u[n] = gl.getUniformLocation(p, n); }
    return { p, u };
  };
  const layer = (w, h) => {
    const tex = gl.createTexture(), fbo = gl.createFramebuffer();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
    for (const [a, b] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, a, b);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    return { tex, fbo, w, h, view: null, ver: -1, n: 0 };
  };
  const size = () => {
    const w = innerWidth, h = innerHeight, d = Math.min(devicePixelRatio || 1, 2, Math.sqrt(1.7e6 / (w * h)));
    W = cv.width = Math.max(1, Math.round(w * d)); H = cv.height = Math.max(1, Math.round(h * d));
    if (L) for (const l of Object.values(L)) { gl.deleteTexture(l.tex); gl.deleteFramebuffer(l.fbo); }
    const q = x => Math.max(1, Math.ceil(x / 4));
    L = { low: layer(q(W), q(H)), low2: layer(q(W), q(H)), hi: layer(W, H), next: layer(W, H), probe: layer(Math.max(8, Math.round(32 * Math.sqrt(W / H))), Math.max(8, Math.round(32 * Math.sqrt(H / W)))) };
    job = null; ver++;
  };
  const init = () => {
    progs = { near: compile(FS(false)), deep: compile(FS(true)), show: compile(SHOW) };
    gl.bindVertexArray(gl.createVertexArray());
    orbTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, orbTex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, TW, TH);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    if (ref) ref.sent = 0;
    L = null; size();
  };

  // ---------- rendering, a few tiles at a time so the fingers never wait ----------
  let ending = null, auto = null, turn = '', job = null, maxI = 400, probedE = null, budget = 60000, fence = null, fenceAt = 0, force = null;
  const TILE = 64;
  // Colour bands: kept as they are while zooming, and re-spaced only when a place shows far too few or too many.
  // The middle colour stays the same, so the change is gentle.
  let tone = { d: 1.38, m: 0, p: 0 };
  const retone = ns => {
    const q = f => Math.sqrt(ns[Math.floor((ns.length - 1) * f)] + .5), spread = Math.max(.002, q(.9) - q(.1)), bands = tone.d * spread;
    if (ns.length < 60 || q(.9) ** 2 - q(.1) ** 2 < 3 || (bands > 2.5 && bands < 11)) return;
    const m = q(.5), t = (tone.d * (m - tone.m) + tone.p) % 6;
    tone = { d: Math.min(800, 5 / spread), m, p: (t + 6) % 6 };
  };
  // Where the detail is, so that a pinch into an empty patch still ends up at the edge of the fractal.
  let spots = null;
  const spot = (v, px, w, h) => {
    const at = (x, y) => { const i = (y * w + x) * 4; return px[i + 3] ? px[i] + px[i + 1] * 256 + px[i + 2] * 65536 : -1; };
    const all = [], half = Math.min(w, h) / 2, calm = new Float64Array(w * h).fill(1e9); let most = 0;
    for (let y = 0; y < h - 1; y++) for (let x = 0; x < w - 1; x++) {
      const a = at(x, y); let d = 0;
      for (const b of [at(x + 1, y), at(x, y + 1)]) if (a >= 0 && b >= 0) d = Math.max(d, Math.abs(a - b)); else if (a >= 0 || b >= 0) d = 1e9;
      if (d < 1e9) most = Math.max(most, d);
      calm[y * w + x] = d;
      all.push([(x + 1 - w / 2) / half, (y + 1 - h / 2) / half, d]);
    }
    const edge = Math.max(3, Math.min(.3 * most, 60)), list = all.filter(p => p[2] >= edge);
    for (const p of list) {                               // share of calm background around it: that is what makes it an edge, and not the middle of a crowd
      const cx = Math.round(p[0] * half + w / 2 - 1), cy = Math.round(p[1] * half + h / 2 - 1); let out = 0, n = 0;
      for (let y = Math.max(0, cy - 2); y <= Math.min(h - 1, cy + 2); y++) for (let x = Math.max(0, cx - 2); x <= Math.min(w - 1, cx + 2); x++) { n++; if (at(x, y) >= 0 && calm[y * w + x] < edge) out++; }
      p[2] = out / n;
    }
    if (list.length) spots = { v, list };                 // an empty view keeps the places known from before
  };
  const ceiling = E => Math.min(CAP, Math.round(3000 + 400 * Math.max(0, -E)));   // some edges would ask for iterations without end
  const limit = E => Math.min(ceiling(E), Math.max(1500, maxI * 4));
  const setup = (v, l, count, jit, probe) => {
    const deep = force ?? v.E < -90, { p, u } = deep ? progs.deep : progs.near;
    gl.useProgram(p); gl.bindFramebuffer(gl.FRAMEBUFFER, l.fbo); gl.viewport(0, 0, l.w, l.h);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, orbTex);
    if (ref.sent < ref.n) {
      const a = ref.sent >> 11, b = (ref.n - 1) >> 11;
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, a, TW, b - a + 1, gl.RGBA, gl.FLOAT, ref.z, a * TW * 4); ref.sent = ref.n;
    }
    const iE = Math.floor(v.E), sc = 2 ** (v.E - iE), o = diff(v, ref, iE), half = Math.min(l.w, l.h) / 2;
    const R = Math.log2(Math.hypot(o[0], o[1]) + sc * Math.hypot(l.w, l.h) / 2 / half) + iE;
    let lo = 0, hi = Math.max(0, Math.min(ref.n - 2, count - 1));
    while (lo < hi) { const m = (lo + hi + 1) >> 1; if (ref.T[m] - 20 > R) lo = m; else hi = m - 1; }
    const len = Math.hypot(ref.ax[lo], ref.ay[lo]) || 1, le = Math.floor(Math.log2(len));
    gl.uniform1i(u.orb, 0); gl.uniform1i(u.refN, ref.n); gl.uniform1i(u.maxI, count); gl.uniform1i(u.skip, lo);
    gl.uniform2f(u.A, ref.ax[lo] / 2 ** le, ref.ay[lo] / 2 ** le); gl.uniform1i(u.Ae, ref.ae[lo] + le);
    gl.uniform1i(u.iE, iE); gl.uniform2f(u.off, o[0], o[1]); gl.uniform1f(u.unit, sc / half);
    gl.uniform2f(u.res, l.w, l.h); gl.uniform2f(u.rc, toNum(ref.x, ref.P, 0), toNum(ref.y, ref.P, 0)); gl.uniform2f(u.jit, jit[0], jit[1]); gl.uniform1i(u.probe, probe ? 1 : 0); gl.uniform3fv(u.pal, PALS[pal]); gl.uniform3f(u.tone, tone.d, tone.m, tone.p);
  };
  const JIT = [[0, 0], [.25, -.375], [-.375, .25], [.375, .375], [-.25, -.25], [0, .45]];
  // Riding by itself: as many pixels as this device can draw before the view has moved on by about one doubling.
  let pxPerMs = 1500, grade = 1;
  const want = () => {
    if (!auto) return 1;
    const px = Math.min(4.5e5, pxPerMs * Math.min(450, 900 / speed)), q = Math.sqrt(px / (W * H));
    if (q < grade * .8 || q > grade * 1.3) grade = Math.max(.2, Math.min(1, q));
    return grade;
  };
  const start = kind => {
    if (kind === 'hi') { const q = want(), w = Math.round(W * q), h = Math.round(H * q); if (L.next.w !== w || L.next.h !== h) { gl.deleteTexture(L.next.tex); gl.deleteFramebuffer(L.next.fbo); L.next = layer(w, h); } }
    const l = L[{ low: 'low2', hi: 'next', aa: 'hi' }[kind]], v = kind === 'aa' ? l.view : { ...view }, tiles = [];
    for (let y = 0; y < l.h; y += TILE) for (let x = 0; x < l.w; x += TILE) tiles.push([x, y]);
    tiles.sort((a, b) => Math.hypot(b[0] - l.w / 2, b[1] - l.h / 2) - Math.hypot(a[0] - l.w / 2, a[1] - l.h / 2)); // centre last = drawn first by pop()
    job = { kind, l, v, ver: kind === 'aa' ? l.ver : ver, tiles, begun: false };
  };
  const moved = j => { const d = diff(j.v, view, view.E); return Math.abs(j.v.E - view.E) > (auto ? 2.5 : .9) || Math.hypot(...d) > (auto ? 3 : .8); };
  const work = () => {
    if (fence) {
      const s = gl.clientWaitSync(fence, gl.SYNC_FLUSH_COMMANDS_BIT, 0), t = performance.now() - fenceAt;
      if (s === gl.TIMEOUT_EXPIRED && t < 4000) return;
      gl.deleteSync(fence); fence = null;
      if (ending) { pxPerMs = .5 * pxPerMs + .5 * ending.px / Math.max(4, performance.now() - ending.at); ending = null; }
      budget = Math.min(4e6, Math.max(TILE * TILE, budget * (t < 24 ? 1.6 : t > 60 ? .5 : 1)));
    }
    if (job && job.ver !== ver && (job.kind === 'aa' || (job.kind === 'hi' && moved(job)))) { if (job.kind === 'hi') L.next.view = null; job = null; }
    if (!job) {
      const sharp = L.hi.ver !== ver || (!auto && L.hi.w !== W);
      if (L.low.ver !== ver && !(sharp && turn === 'low')) start('low'); else if (sharp) start('hi'); else if (L.hi.n < JIT.length) start('aa'); else return;
    }
    const j = job, { l, v } = j; turn = j.kind;
    if (!j.begun) {
      if (!ref || ref.P < -v.E + 60 || Math.hypot(...diff(v, ref, v.E)) > 3) { ref = newRef(v, ref); probedE = null; }
      const look = probedE === null || Math.abs(probedE - v.E) > .5;
      if (!extend(ref, (look ? limit(v.E) : maxI) + 2, 7)) return;
      if (look) {                                         // a tiny look tells how many iterations this place needs
        setup(v, L.probe, limit(v.E), [0, 0], true); gl.disable(gl.BLEND); gl.disable(gl.SCISSOR_TEST); gl.drawArrays(gl.TRIANGLES, 0, 3);
        const { w, h } = L.probe, px = new Uint8Array(w * h * 4), ns = []; gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
        for (let i = 0; i < px.length; i += 4) if (px[i + 3]) ns.push(px[i] + px[i + 1] * 256 + px[i + 2] * 65536);
        if (ns.length) { ns.sort((a, b) => a - b); retone(ns); maxI = Math.min(ceiling(v.E), Math.round(ns[Math.floor(ns.length * .96)] * 1.6 + 250)); }
        probedE = v.E; spot(v, px, w, h);
        if (!extend(ref, maxI + 2, 1e9)) return;
      }
      j.max = maxI; j.begun = true; j.at = performance.now();
      if (j.kind !== 'aa') { l.view = v; l.ver = -1; l.n = 0; gl.bindFramebuffer(gl.FRAMEBUFFER, l.fbo); gl.disable(gl.SCISSOR_TEST); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); }
    }
    setup(v, l, j.max, j.kind === 'aa' ? JIT[l.n] : [0, 0], false);
    if (j.kind === 'aa') { gl.enable(gl.BLEND); gl.blendColor(0, 0, 0, 1 / (l.n + 1)); gl.blendFunc(gl.CONSTANT_ALPHA, gl.ONE_MINUS_CONSTANT_ALPHA); } else gl.disable(gl.BLEND);
    gl.enable(gl.SCISSOR_TEST);
    for (let a = 0; j.tiles.length && a < budget; a += TILE * TILE) { const [x, y] = j.tiles.pop(); gl.scissor(x, y, TILE, TILE); gl.drawArrays(gl.TRIANGLES, 0, 3); }
    gl.disable(gl.SCISSOR_TEST); gl.disable(gl.BLEND);
    fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0); fenceAt = performance.now(); gl.flush();
    if (!j.tiles.length) {
      if (j.kind === 'aa') l.n++;
      else { l.ver = j.ver; l.n = 1; if (j.kind === 'low') [L.low, L.low2] = [L.low2, L.low]; else { [L.hi, L.next] = [L.next, L.hi]; L.next.view = null; } }
      if (j.kind === 'hi') ending = { px: l.w * l.h, at: j.at };
      job = null;
    }
  };
  const paint = () => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, W, H);
    gl.clearColor(.04, .016, .125, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    const { p, u } = progs.show; gl.useProgram(p); gl.activeTexture(gl.TEXTURE0);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const put = l => {
      if (!l.view) return;
      const k = 2 ** (l.view.E - view.E), d = diff(l.view, view, view.E);
      if (k > 1e6 || k < 1e-4 || Math.hypot(...d) > 1e6) return;
      gl.bindTexture(gl.TEXTURE_2D, l.tex); gl.uniform1i(u.tex, 0); gl.uniform2f(u.res, W, H); gl.uniform2f(u.d, d[0], d[1]); gl.uniform1f(u.k, k);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    };
    const old = L.hi.view ? L.hi.view.E - view.E : 99, low = L.low.view ? L.low.view.E - view.E : 99;
    if (old - low > 2) { put(L.hi); put(L.low); } else { put(L.low); put(L.hi); }   // the sharper one goes on top
    if (job && job.kind === 'hi') put(L.next);
    gl.disable(gl.BLEND);
  };

  // ---------- moving ----------
  const unit = () => Math.min(innerWidth, innerHeight) / 2;
  const at = (x, y) => [(x - innerWidth / 2) / unit(), (innerHeight / 2 - y) / unit()];
  const move = (x0, y0, x1, y1, f) => {                   // the point under (x0,y0) goes to (x1,y1), zoomed in f times
    const a = at(x0, y0), b = at(x1, y1), E = Math.min(2.5, view.E - Math.log2(f)), E0 = view.E;
    view.E = Math.min(E, E0); sync(); view.E = E;
    view.x += toBig(a[0], E0, view.P) - toBig(b[0], E, view.P);
    view.y += toBig(a[1], E0, view.P) - toBig(b[1], E, view.P);
    if (f > 1 && spots) {                                 // the nearest detail never slips off the screen while zooming in
      const k = 2 ** (spots.v.E - E), o = diff(spots.v, view, E); let near = 1e9, dx = 0, dy = 0;
      for (const [x, y] of spots.list) { const u = o[0] + x * k - b[0], w = o[1] + y * k - b[1], q = Math.hypot(u, w); if (q < near) { near = q; dx = u; dy = w; } }
      const over = near < 1e9 ? near - Math.max(.45, near / f) : 0;
      if (over > 0) { view.x += toBig(over * dx / near, E, view.P); view.y += toBig(over * dy / near, E, view.P); }
    }
    const lim = 3n << BigInt(view.P); for (const k of ['x', 'y']) view[k] = view[k] > lim ? lim : view[k] < -lim ? -lim : view[k];
    ver++;
  };
  let glide = null, tap = null;
  const dive = (x, y, f) => { glide = { x, y, left: Math.log2(f), last: performance.now() }; };
  const hide = () => $('hint').classList.add('off');
  const fingers = new Map();
  cv.addEventListener('pointerdown', e => {
    try { cv.setPointerCapture(e.pointerId); } catch {}
    fingers.set(e.pointerId, { x: e.clientX, y: e.clientY }); glide = null;
    const now = performance.now();
    if (fingers.size === 1) {
      if (tap && !tap.moved && now - tap.t < 320 && Math.hypot(e.clientX - tap.x, e.clientY - tap.y) < 40) { dive(e.clientX, e.clientY, 4); tap = null; hide(); }
      else tap = { t: now, x: e.clientX, y: e.clientY, moved: false };
    } else tap = null;
  });
  cv.addEventListener('pointermove', e => {
    const f = fingers.get(e.pointerId); if (!f) return;
    const two = [...fingers.values()].slice(0, 2), mid = () => two.length < 2 ? [f.x, f.y, 1] : [(two[0].x + two[1].x) / 2, (two[0].y + two[1].y) / 2, Math.max(20, Math.hypot(two[0].x - two[1].x, two[0].y - two[1].y))];
    const a = mid(); f.x = e.clientX; f.y = e.clientY; const b = mid();
    if (tap && Math.hypot(f.x - tap.x, f.y - tap.y) > 8) tap.moved = true;
    if (two.length === 2 && !two.includes(f)) return;
    if (two.length === 1 && tap && !tap.moved) return;
    move(a[0], a[1], b[0], b[1], b[2] / a[2]); hide();
  });
  for (const t of ['pointerup', 'pointercancel']) cv.addEventListener(t, e => fingers.delete(e.pointerId));
  cv.addEventListener('wheel', e => { e.preventDefault(); glide = null; move(e.clientX, e.clientY, e.clientX, e.clientY, 2 ** (-Math.max(-120, Math.min(120, e.deltaY * (e.deltaMode ? 30 : 1))) / 240)); hide(); }, { passive: false });
  cv.addEventListener('keydown', e => {
    const w = innerWidth / 2, h = innerHeight / 2, s = 60, k = { ArrowLeft: [s, 0], ArrowRight: [-s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] }[e.key];
    if (k) move(w, h, w + k[0], h + k[1], 1); else if (e.key === '+' || e.key === '=') dive(w, h, 2); else if (e.key === '-') dive(w, h, .5); else return;
    e.preventDefault(); hide();
  });
  $('home').addEventListener('click', () => restart());
  $('colors').addEventListener('click', () => { pal = (pal + 1) % PALS.length; ver++; job = null; });

  // ---------- by itself: rides the edge, a new way every time ----------
  let speed = 1;
  const place = (x, y) => ({ x: view.x + toBig(x, view.E, view.P), y: view.y + toBig(y, view.E, view.P), P: view.P });
  const aim = () => {
    const o = diff(spots.v, view, view.E), k = 2 ** (spots.v.E - view.E), u = Math.min(innerWidth, innerHeight), X = innerWidth / u * .85, Y = innerHeight / u * .7;
    const all = spots.list.map(p => [o[0] + p[0] * k, o[1] + p[1] * k, p[2]]), seen = all.filter(p => Math.abs(p[0]) < X && Math.abs(p[1]) < Y);
    const was = auto.to && diff(auto.to, view, view.E), nearest = (l, c) => l.reduce((a, b) => Math.hypot(b[0] - c[0], b[1] - c[1]) < Math.hypot(a[0] - c[0], a[1] - c[1]) ? b : a);
    let to;
    if (!was || auto.turn - view.E > 2.5) {               // choose a new way, at random, where fractal meets background
      const reach = was ? seen.filter(p => Math.hypot(p[0], p[1]) < .75) : seen, good = reach.filter(p => p[2] > .3 && p[2] < .9), from = good.length ? good : reach.length ? [...reach].sort((a, b) => b[2] - a[2]).slice(0, 5) : seen;
      to = from.length ? from[Math.floor(Math.random() * from.length)] : nearest(all, [0, 0]); auto.turn = view.E;
    } else {                                              // stay on the same edge, now that it is seen more finely
      const fine = seen.filter(p => p[2] > .2); to = nearest(fine.length ? fine : seen.length ? seen : all, was);
    }
    auto.to = place(to[0], to[1]); auto.spots = spots;
  };
  const ride = now => {
    const dt = Math.min(.05, Math.max(0, now - auto.last) / 1000); auto.last = now;
    if (fingers.size) { auto.to = null; auto.mark = now; auto.markE = view.E; return; }
    if (!spots) return;
    if (!auto.to || auto.spots !== spots) aim();
    auto.go = Math.min(1, auto.go + dt);
    // never faster than the picture can follow, so it stays sharp
    const blur = L.hi.view ? L.hi.view.E - view.E + .5 * Math.log2(Math.max(1, 4.5e5 / (L.hi.w * L.hi.h))) : 0, stale = spots.v.E - view.E;
    const fit = x => Math.min(1, Math.max(0, x)), v = speed * auto.go * fit((2.3 + .28 * speed - blur) / 1.2) * fit((4 - stale) / 1.5);
    const d = diff(auto.to, view, view.E), q = 1 - Math.exp(-dt * (.5 + 1.6 * v));
    const E = view.E - v * dt; view.E = E; sync();
    view.x += toBig(d[0] * q, E, view.P); view.y += toBig(d[1] * q, E, view.P); ver++;
    if (now - auto.mark > 9000) {                         // too heavy to go on from here: a fresh dive from the top
      if (auto.markE - view.E < .25 * Math.min(1, speed)) restart();
      auto.mark = now; auto.markE = view.E;
    }
  };
  const restart = () => { glide = null; ref = null; spots = null; tone = { d: 1.38, m: 0, p: 0 }; home(); if (auto) { auto.to = null; auto.go = 0; auto.mark = performance.now(); auto.markE = view.E; } };
  const setAuto = on => {
    glide = null; auto = on ? { to: null, spots: null, turn: view.E, go: 0, last: performance.now(), mark: performance.now(), markE: view.E } : null;
    $('auto').textContent = on ? 'עצור' : 'אוטומטי'; $('auto').setAttribute('aria-pressed', on); $('pace').hidden = !on; if (on) hide();
  };
  $('auto').addEventListener('click', () => setAuto(!auto));
  const pace = $('speed'), top = $('limit');              // slider value = log2(doublings per second)
  const keep = (k, v) => { try { localStorage.setItem(k, v); } catch {} };
  const read = () => { speed = 2 ** +pace.value; const f = 2 ** speed; $('rate').textContent = 'פי ' + (f < 10 ? f.toFixed(1) : Math.round(f).toLocaleString('en-US')) + ' בשנייה'; };
  const cap = () => {
    const v = Math.round(Math.min(1000, Math.max(30, +top.value || 1000)));
    top.value = v; pace.max = Math.log2(Math.log2(v)); read(); keep('fractal-limit', v);
  };
  pace.addEventListener('input', () => { read(); keep('fractal-speed', pace.value); });
  top.addEventListener('change', cap);
  top.addEventListener('keydown', e => { if (e.key === 'Enter') top.blur(); });
  try { top.value = localStorage.getItem('fractal-limit') ?? 1000; } catch {}
  cap();
  try { pace.value = localStorage.getItem('fractal-speed') ?? 0; } catch {}
  read();

  const label = () => {
    const l = (START.E - view.E) * Math.log10(2);
    $('depth').textContent = l < 6 ? '×' + (l < 1 ? (10 ** l).toFixed(1) : Math.round(10 ** l).toLocaleString('en-US'))
      : '×10' + String(Math.floor(l)).replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);
  };
  let seen = -1, dead = false;
  const frame = now => {
    requestAnimationFrame(frame);
    if (dead) return;
    if (glide) {
      const s = Math.sign(glide.left) * Math.min(Math.abs(glide.left), 5 * Math.min(.05, Math.max(0, now - glide.last) / 1000)); glide.last = now; glide.left -= s;
      move(glide.x, glide.y, glide.x, glide.y, 2 ** s); if (!glide.left) glide = null;
    }
    if (auto && !glide) ride(now);
    work(); paint();
    if (seen !== ver) { seen = ver; label(); }
  };
  if (!gl) { $('hint').textContent = 'הדפדפן הזה לא תומך בגרפיקה שהפרקטל צריך (WebGL 2)'; }
  else {
    cv.addEventListener('webglcontextlost', e => { e.preventDefault(); dead = true; fence = null; job = null; });
    cv.addEventListener('webglcontextrestored', () => { init(); dead = false; });
    home(); init();
    addEventListener('resize', size);
    requestAnimationFrame(frame);
  }
  if (self.__test) self.__test({ set: (x, y, P, E, f) => { view = { x, y, P, E }; force = f; ref = null; ver++; sync(); }, dive: () => ({ auto: !!auto, blur: L.hi.view && L.hi.view.E - view.E }), idle: () => !job && !fence && L.hi.ver === ver && L.hi.n >= JIT.length, info: () => ({ maxI, refN: ref && ref.n, E: view.E, P: view.P, budget: Math.round(budget) }) });
}

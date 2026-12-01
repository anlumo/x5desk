// Background removal on flat frames (R'G'B', sRGB-encoded values): the person network's input cut around the
// followed subject, its mask kept to the subject's region and smoothed over time, a guided filter fitting it to the
// frame, and a background composited behind the subject in linear light. Mask and grid pixels sit at (i + ½) / side of
// the crop square. OUTFMT is replaced by the frame's storage format. Each entry point has bindings of its own (auto
// layout).

// the network's side, the guided filter's grid side over the crop
const N = 192u;
const G = 384u;

fn lin(c: vec3f) -> vec3f {
    let a = abs(c);
    return sign(c) * select(pow((a + 0.055) / 1.055, vec3f(2.4)), a / 12.92, a <= vec3f(0.04045));
}

fn enc(l: vec3f) -> vec3f {
    let a = max(l, vec3f(0.0));
    return select(1.055 * pow(a, vec3f(1.0 / 2.4)) - 0.055, 12.92 * a, a <= vec3f(0.0031308));
}

struct U {
    // the crop square in frame pixels (left, top, side, 1; w 0: no subject this frame), the last frame's (w 0: none)
    crop: vec4f,
    prev: vec4f,
    // the subject's box in network pixels: left, top, right, bottom
    bx: vec4f,
    // network output strides (elements: channel, row, column), spare
    st: vec4u,
    // the background colour, linear
    col: vec4f,
    // background: 0 colour, 1 still, 2 blur, 3 none (the subject on alpha 0); blur: frame pixels per low-resolution
    // pixel, Gaussian taps each side, σ in low-resolution pixels
    mode: u32,
    d: u32,
    r: u32,
    sig: f32,
}

// ---- the network's input: the crop, planar RGB as (c − ½) / ½, k × k taps a pixel; outside the frame mid grey (0)

struct Cu {
    crop: vec4f,
}

@group(0) @binding(0) var<uniform> cu: Cu;
@group(0) @binding(1) var csrc: texture_2d<f32>;
@group(0) @binding(2) var csmp: sampler;
@group(0) @binding(3) var<storage, read_write> cnet: array<f32>;

@compute @workgroup_size(8, 8)
fn cut(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(N)) {
        return;
    }
    let d = vec2f(textureDimensions(csrc));
    let k = u32(cu.crop.w);
    var a = vec3f(0.0);
    for (var t = 0u; t < k * k; t++) {
        let o = (vec2f(f32(t % k), f32(t / k)) + 0.5) / f32(k);
        let p = cu.crop.xy + (vec2f(id.xy) + o) * cu.crop.z / f32(N);
        let c = textureSampleLevel(csrc, csmp, p / d, 0.0).rgb;
        a += select(vec3f(0.5), c, all(p >= vec2f(0.0)) && all(p < d));
    }
    let c = clamp(a / f32(k * k), vec3f(0.0), vec3f(1.0)) * 2.0 - 1.0;
    let i = id.y * N + id.x;
    cnet[i] = c.r;
    cnet[i + N * N] = c.g;
    cnet[i + 2u * N * N] = c.b;
}

// ---- the subject's region: the pixels the network calls person (p > ½) joined to the box's middle through such
// pixels, swept along rows and columns until nothing joins; every other person in the crop stays background, and so
// does whatever the network leaves out inside the outline (the gap between an arm and the body: no filling)

const PT = 0.5;
// a newly found probability keeps this much of the last frame's (warped into this crop) where they nearly agree, none
// where they differ by much more than TS (a gap that opens, a limb that moves: at once)
const TW = 0.5;
const TS = 0.3;
// a mask whose area falls under this share of the last one's (the network missed the subject) holds the last one, for
// up to HOLD frames
const DROP = 0.3;
const HOLD = 4u;

@group(0) @binding(4) var<uniform> ku: U;
@group(0) @binding(5) var<storage, read> kprob: array<f32>;
@group(0) @binding(6) var<storage, read> klast: array<f32>;
@group(0) @binding(7) var<storage, read_write> kreach: array<u32>;
@group(0) @binding(8) var<storage, read_write> kout: array<f32>;
// the last mask's area (pixels over ½), frames held
@group(0) @binding(9) var<storage, read_write> kst: array<u32, 2>;

var<workgroup> moved: u32;
var<workgroup> area: atomic<u32>;

fn pr(x: u32, y: u32) -> f32 {
    return kprob[ku.st.x + ku.st.y * y + ku.st.z * x];
}

// one line (N pixels from i0, step apart) both ways: a person pixel next to a joined one joins (0 not the person's,
// 1 the person's, 2 joined); whether any did
fn sweep(i0: u32, step: u32) -> bool {
    var ch = false;
    for (var w = 0u; w < 2u; w++) {
        var on = false;
        for (var j = 0u; j < N; j++) {
            let i = i0 + select(j, N - 1u - j, w == 1u) * step;
            let v = kreach[i];
            on = v != 0u && (on || v == 2u);
            if on && v == 1u {
                kreach[i] = 2u;
                ch = true;
            }
        }
    }
    return ch;
}

// the last frame's mask at network pixel q of this crop (0 outside its crop)
fn last(q: vec2f) -> f32 {
    let p = ku.crop.xy + q * ku.crop.z / f32(N);
    let r = (p - ku.prev.xy) / ku.prev.z * f32(N) - 0.5;
    let r0 = floor(r);
    let f = r - r0;
    var s = 0.0;
    for (var t = 0u; t < 4u; t++) {
        let o = vec2i(i32(t % 2u), i32(t / 2u));
        let c = vec2i(r0) + o;
        let w = select(1.0 - f, f, vec2<bool>(o.x == 1, o.y == 1));
        if all(c >= vec2i(0)) && all(c < vec2i(i32(N))) {
            s += w.x * w.y * klast[u32(c.y) * N + u32(c.x)];
        }
    }
    return s;
}

@compute @workgroup_size(192)
fn keep(@builtin(local_invocation_index) t: u32) {
    let b = ku.bx;
    // seeds: the box's middle (the torso, whatever the arms and legs do)
    let c0 = mix(b.xy, b.zw, vec2f(0.3, 0.2));
    let c1 = mix(b.xy, b.zw, vec2f(0.7, 0.8));
    if t == 0u {
        atomicStore(&area, 0u);
    }
    for (var x = 0u; x < N; x++) {
        let q = vec2f(f32(x), f32(t)) + 0.5;
        let seed = all(q >= c0) && all(q <= c1);
        kreach[t * N + x] = select(0u, select(1u, 2u, seed), pr(x, t) > PT);
    }
    for (var it = 0u; it < 64u; it++) {
        if t == 0u {
            moved = 0u;
        }
        storageBarrier();
        workgroupBarrier();
        let a = sweep(t * N, 1u);
        storageBarrier();
        let c = sweep(t, N);
        if a || c {
            moved = 1u;
        }
        storageBarrier();
        let m = workgroupUniformLoad(&moved);
        workgroupBarrier();
        if m == 0u {
            break;
        }
    }
    // the probability within 2 pixels of the region (its soft edge; outside the region it is the network's own, so a
    // gap stays as low as the network has it), inside the box grown by a third of its width either way, a tenth of its
    // height above and a twenty-fifth below (the feet: a shadow or a reflection on wet ground joins them), fading over
    // 4 pixels (someone touching the subject joins the region but stays out beyond)
    let g0 = (b.zw - b.xy) * vec2f(0.35, 0.1);
    let g1 = (b.zw - b.xy) * vec2f(0.35, 0.04);
    var n = 0u;
    for (var x = 0u; x < N; x++) {
        var near = false;
        for (var j = 0u; j < 25u; j++) {
            let c = clamp(vec2i(i32(x), i32(t)) + vec2i(i32(j % 5u), i32(j / 5u)) - 2, vec2i(0), vec2i(i32(N) - 1));
            near = near || kreach[u32(c.y) * N + u32(c.x)] == 2u;
        }
        let q = vec2f(f32(x), f32(t)) + 0.5;
        let o = max(max(b.xy - g0 - q, q - b.zw - g1), vec2f(0.0));
        let gate = 1.0 - smoothstep(0.0, 4.0, length(o));
        let v = select(0.0, pr(x, t), near) * gate;
        kout[t * N + x] = v;
        n += u32(v > 0.5);
    }
    atomicAdd(&area, n);
    storageBarrier();
    workgroupBarrier();
    let ar = atomicLoad(&area);
    let was = ku.prev.w > 0.0;
    let hold = was && kst[1] < HOLD && f32(ar) < DROP * f32(kst[0]);
    for (var x = 0u; x < N; x++) {
        let i = t * N + x;
        let q = vec2f(f32(x), f32(t)) + 0.5;
        if was {
            let l = last(q);
            let d = l - kout[i];
            kout[i] = select(kout[i] + TW * d * exp(-d * d / (TS * TS)), l, hold);
        }
    }
    if t == 0u {
        kst[0] = select(ar, kst[0], hold);
        kst[1] = select(0u, kst[1] + 1u, hold);
    }
}

// ---- guided filter (colour guide, He et al.) on a G × G grid over the crop: the guide the frame's mean over each
// cell, the input the mask steepened about ½ by GH, 0 under 0.4 and 1 over 0.6 (the network's edge is soft at its
// resolution: the filter then puts it where the picture has it; and a pixel it leans to call background, such as the
// gap between two legs it is unsure of, stays background instead of keeping part of the place behind); coefficients
// over (2 GR + 1)² cells, regularised by GEPS, their mean over the same window, applied to the frame's own pixels. A
// cell is half a network pixel: the window spans 6.5 network pixels. The fit follows colour, so a gap the network
// opened stays open where the picture tells it from the subject, whatever its width; where it can't (a colour like the
// subject's), the mask is averaged over the window, and a gap narrower than that fills in part

const GR = 6;
const GEPS = 0.001;
const GH = 5.0;

@group(0) @binding(10) var<uniform> gu: U;
@group(0) @binding(11) var gsrc: texture_2d<f32>;
@group(0) @binding(12) var gsmp: sampler;
@group(0) @binding(13) var<storage, read> gmask: array<f32>;
@group(0) @binding(14) var gout: texture_storage_2d<rgba32float, write>;

fn mk(x: i32, y: i32) -> f32 {
    let s = i32(N) - 1;
    return gmask[u32(clamp(y, 0, s)) * N + u32(clamp(x, 0, s))];
}

@compute @workgroup_size(8, 8)
fn gfi(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(G)) {
        return;
    }
    let d = vec2f(textureDimensions(gsrc));
    let cs = gu.crop.z / f32(G);
    let k = u32(clamp(ceil(cs), 1.0, 4.0));
    var c = vec3f(0.0);
    for (var t = 0u; t < k * k; t++) {
        let o = (vec2f(f32(t % k), f32(t / k)) + 0.5) / f32(k);
        c += textureSampleLevel(gsrc, gsmp, (gu.crop.xy + (vec2f(id.xy) + o) * cs) / d, 0.0).rgb;
    }
    let m = (vec2f(id.xy) + 0.5) * f32(N) / f32(G) - 0.5;
    let m0 = floor(m);
    let f = m - m0;
    let x = i32(m0.x);
    let y = i32(m0.y);
    let v = mix(mix(mk(x, y), mk(x + 1, y), f.x), mix(mk(x, y + 1), mk(x + 1, y + 1), f.x), f.y);
    textureStore(gout, id.xy, vec4f(c / f32(k * k), clamp((v - 0.5) * GH + 0.5, 0.0, 1.0)));
}

@group(0) @binding(15) var ain: texture_2d<f32>;
@group(0) @binding(16) var aout: texture_storage_2d<rgba32float, write>;

fn at(t: texture_2d<f32>, x: i32, y: i32) -> vec4f {
    let s = i32(G) - 1;
    return textureLoad(t, vec2i(clamp(x, 0, s), clamp(y, 0, s)), 0);
}

// a = (Σ + GEPS)⁻¹ cov(colour, p), b = mean p − a · mean colour
@compute @workgroup_size(8, 8)
fn gfa(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(G)) {
        return;
    }
    var mc = vec3f(0.0);
    var mp = 0.0;
    var cp = vec3f(0.0);
    var dg = vec3f(0.0);
    var od = vec3f(0.0);
    for (var j = -GR; j <= GR; j++) {
        for (var i = -GR; i <= GR; i++) {
            let v = at(ain, i32(id.x) + i, i32(id.y) + j);
            let c = v.xyz;
            mc += c;
            mp += v.w;
            cp += c * v.w;
            dg += c * c;
            od += c.xxy * c.yzz;
        }
    }
    let n = f32((2 * GR + 1) * (2 * GR + 1));
    mc /= n;
    mp /= n;
    let cv = cp / n - mc * mp;
    let dd = dg / n - mc * mc + GEPS;
    let oo = od / n - mc.xxy * mc.yzz;
    // Σ's columns; its inverse's rows are their cross products over the determinant
    let s0 = vec3f(dd.x, oo.x, oo.y);
    let s1 = vec3f(oo.x, dd.y, oo.z);
    let s2 = vec3f(oo.y, oo.z, dd.z);
    let r0 = cross(s1, s2);
    let a = vec3f(dot(r0, cv), dot(cross(s2, s0), cv), dot(cross(s0, s1), cv)) / dot(s0, r0);
    textureStore(aout, id.xy, vec4f(a, mp - dot(a, mc)));
}

@group(0) @binding(17) var bin: texture_2d<f32>;
@group(0) @binding(18) var bout: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn gfb(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(G)) {
        return;
    }
    var s = vec4f(0.0);
    for (var j = -GR; j <= GR; j++) {
        for (var i = -GR; i <= GR; i++) {
            s += at(bin, i32(id.x) + i, i32(id.y) + j);
        }
    }
    textureStore(bout, id.xy, s / f32((2 * GR + 1) * (2 * GR + 1)));
}

// ---- the colours an edge pixel mixes: per grid cell, the frame's mean colour where alpha is high (the subject's) and
// where it is low (the old background's) over (2 FR + 1)² cells, in linear light, weighted by alpha², (1 − alpha)²

const FR = 6;

@group(0) @binding(40) var fin: texture_2d<f32>;
@group(0) @binding(41) var fab: texture_2d<f32>;
@group(0) @binding(42) var ffg: texture_storage_2d<rgba16float, write>;
@group(0) @binding(43) var fbg: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn fgbg(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= vec2u(G)) {
        return;
    }
    var f = vec4f(0.0);
    var b = vec4f(0.0);
    for (var j = -FR; j <= FR; j++) {
        for (var i = -FR; i <= FR; i++) {
            let x = i32(id.x) + i;
            let y = i32(id.y) + j;
            let c = at(fin, x, y).rgb;
            let k = at(fab, x, y);
            let a = clamp(dot(k.xyz, c) + k.w, 0.0, 1.0);
            let l = lin(c);
            f += vec4f(l, 1.0) * a * a;
            b += vec4f(l, 1.0) * (1.0 - a) * (1.0 - a);
        }
    }
    textureStore(ffg, id.xy, vec4f(f.rgb / max(f.a, 1e-6), f32(f.a > 1e-3)));
    textureStore(fbg, id.xy, vec4f(b.rgb / max(b.a, 1e-6), f32(b.a > 1e-3)));
}

// ---- alpha per frame pixel: the mean coefficients (bilinear) on the pixel's own colour; 0 outside the crop or
// without a subject

@group(0) @binding(19) var<uniform> au: U;
@group(0) @binding(20) var asrc: texture_2d<f32>;
@group(0) @binding(21) var aab: texture_2d<f32>;
@group(0) @binding(22) var aal: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn alpha(@builtin(global_invocation_id) id: vec3u) {
    let d = textureDimensions(aal);
    if any(id.xy >= d) {
        return;
    }
    var a = 0.0;
    let q = (vec2f(id.xy) + 0.5 - au.crop.xy) / au.crop.z * f32(G) - 0.5;
    if au.crop.w > 0.0 && all(q > vec2f(-0.5)) && all(q < vec2f(f32(G) - 0.5)) {
        let q0 = floor(q);
        let f = q - q0;
        let x = i32(q0.x);
        let y = i32(q0.y);
        let c0 = mix(at(aab, x, y), at(aab, x + 1, y), f.x);
        let c = mix(c0, mix(at(aab, x, y + 1), at(aab, x + 1, y + 1), f.x), f.y);
        a = clamp(dot(c.xyz, textureLoad(asrc, id.xy, 0).rgb) + c.w, 0.0, 1.0);
    }
    textureStore(aal, id.xy, vec4f(a, 0.0, 0.0, 0.0));
}

// ---- blur: the background alone (normalised convolution: light weighted by 1 − alpha, so the subject leaves no halo)
// averaged over d × d pixels, a Gaussian across, then down, in linear light

@group(0) @binding(23) var<uniform> lu: U;
@group(0) @binding(24) var lsrc: texture_2d<f32>;
@group(0) @binding(25) var lal: texture_2d<f32>;
@group(0) @binding(26) var lout: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3u) {
    let o = textureDimensions(lout);
    if any(id.xy >= o) {
        return;
    }
    let d = textureDimensions(lsrc);
    var s = vec4f(0.0);
    for (var j = 0u; j < lu.d * lu.d; j++) {
        let p = id.xy * lu.d + vec2u(j % lu.d, j / lu.d);
        if all(p < d) {
            let w = 1.0 - textureLoad(lal, p, 0).x;
            s += vec4f(lin(textureLoad(lsrc, p, 0).rgb) * w, w);
        }
    }
    textureStore(lout, id.xy, s / f32(lu.d * lu.d));
}

@group(0) @binding(27) var<uniform> hu: U;
@group(0) @binding(28) var hin: texture_2d<f32>;
@group(0) @binding(29) var hout: texture_storage_2d<rgba16float, write>;

fn gauss(id: vec2u, step: vec2i) {
    let d = vec2i(textureDimensions(hout));
    if any(vec2i(id) >= d) {
        return;
    }
    var s = vec4f(0.0);
    for (var i = -i32(hu.r); i <= i32(hu.r); i++) {
        let p = vec2i(id) + i * step;
        // off the edge: no weight (the division by the weight's sum makes up for it)
        if all(p >= vec2i(0)) && all(p < d) {
            s += exp(-f32(i * i) / (2.0 * hu.sig * hu.sig)) * textureLoad(hin, p, 0);
        }
    }
    textureStore(hout, id, s);
}

@compute @workgroup_size(8, 8)
fn bh(@builtin(global_invocation_id) id: vec3u) {
    gauss(id.xy, vec2i(1, 0));
}

@compute @workgroup_size(8, 8)
fn bv(@builtin(global_invocation_id) id: vec3u) {
    gauss(id.xy, vec2i(0, 1));
}

// ---- the still scaled to cover the frame, centred, a box over each pixel's footprint (once, into a frame-sized copy)

@group(0) @binding(30) var vin: texture_2d<f32>;
@group(0) @binding(31) var vsmp: sampler;
@group(0) @binding(32) var vout: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8)
fn cover(@builtin(global_invocation_id) id: vec3u) {
    let o = vec2f(textureDimensions(vout));
    if any(vec2f(id.xy) >= o) {
        return;
    }
    let i = vec2f(textureDimensions(vin));
    let s = max(o.x / i.x, o.y / i.y);
    let k = u32(clamp(ceil(1.0 / s), 1.0, 8.0));
    var c = vec4f(0.0);
    for (var t = 0u; t < k * k; t++) {
        let f = vec2f(id.xy) + (vec2f(f32(t % k), f32(t / k)) + 0.5) / f32(k);
        c += textureSampleLevel(vin, vsmp, ((f - o / 2.0) / s + i / 2.0) / i, 0.0);
    }
    textureStore(vout, id.xy, c / f32(k * k));
}

// ---- the composite: the background under the subject by alpha, in linear light; the frame's alpha kept. Without a
// background, the subject's colour with alpha as the frame's alpha (straight, not premultiplied)

@group(0) @binding(33) var<uniform> ou: U;
@group(0) @binding(34) var osrc: texture_2d<f32>;
@group(0) @binding(35) var oal: texture_2d<f32>;
@group(0) @binding(36) var olo: texture_2d<f32>;
@group(0) @binding(37) var oimg: texture_2d<f32>;
@group(0) @binding(38) var osmp: sampler;
@group(0) @binding(39) var odst: texture_storage_2d<OUTFMT, write>;
@group(0) @binding(44) var ofg: texture_2d<f32>;
@group(0) @binding(45) var obg: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn over(@builtin(global_invocation_id) id: vec3u) {
    let d = textureDimensions(odst);
    if any(id.xy >= d) {
        return;
    }
    let c = textureLoad(osrc, id.xy, 0);
    let a = textureLoad(oal, id.xy, 0).x;
    var b = ou.col.rgb;
    if ou.mode == 1u {
        b = lin(textureLoad(oimg, id.xy, 0).rgb);
    } else if ou.mode == 2u {
        let l = textureSampleLevel(olo, osmp, (vec2f(id.xy) + 0.5) / (f32(ou.d) * vec2f(textureDimensions(olo))), 0.0);
        // no background within the blur's reach (inside the subject): the frame's own, under alpha 1 there anyway
        b = select(lin(c.rgb), l.rgb / l.a, l.a > 1e-4);
    }
    // the subject's colour in an edge pixel: the pixel less the old background's share (frame ≈ a·subject +
    // (1 − a)·old background, linear light), the subject's mean colour nearby in its place as alpha falls under ¾
    // (where that share is most of the pixel, its estimate least sure, and the place behind would show through)
    var s = lin(c.rgb);
    if a > 0.0 && a < 1.0 {
        let uv = (vec2f(id.xy) + 0.5 - ou.crop.xy) / ou.crop.z;
        let f = textureSampleLevel(ofg, osmp, uv, 0.0);
        let o = textureSampleLevel(obg, osmp, uv, 0.0);
        let d = clamp((s - (1.0 - a) * select(s, o.rgb, o.a > 0.5)) / a, vec3f(0.0), vec3f(1.0));
        s = mix(select(d, f.rgb, f.a > 0.5), d, smoothstep(0.25, 0.75, a));
    }
    if ou.mode == 3u {
        textureStore(odst, id.xy, vec4f(enc(s), a));
        return;
    }
    textureStore(odst, id.xy, vec4f(enc(mix(b, s, a)), c.a));
}

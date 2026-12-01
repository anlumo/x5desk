//! Background removal on flat frames: the followed person kept, a background in place of everything else. Per frame,
//! from the subject's box (frame pixels): a square crop around it ([`crop`]) into the person network (PP-HumanSeg,
//! `seg`) at its 192², within the frame (the network's work submitted after the crop, before the frame's rest:
//! `export::Fx::sub`); the pixels it calls person that join the box's middle kept, the rest of the crop (other
//! people, a gap inside the outline) background; that mask smoothed over time along the track (the last frame's warped
//! into this crop, mixed in where the two nearly agree) and fitted to the frame by a guided filter (He et al., colour
//! guide: coefficients on a 384² grid over the crop, applied to each frame pixel's own colour); then a colour, a still
//! scaled to cover the frame, or the frame blurred around the subject (the subject's light left out of the blur)
//! behind it, in linear light, or none: the subject on alpha 0. A frame without a box is all background. `matte.wgsl`.
//! A live output splits the work ([`Matte::split`]): the mask on a recent frame where the network may be waited for,
//! each frame's own passes ([`Fit`]) where nothing may wait.

use crate::{Ctx, fi, run, seg, tv};

/// The crop's side over the box's larger one.
pub const MARGIN: f32 = 1.25;
/// The guided filter's grid side over the crop (`matte.wgsl` `G`).
const G: u32 = 2 * seg::SIDE;

/// What replaces the background.
#[derive(Clone, Debug, PartialEq)]
pub enum Back {
    /// sRGB
    Color([u8; 3]),
    /// RGBA8 sRGB, width, height: scaled to cover the frame, centred
    Image(Vec<u8>, u32, u32),
    /// The frame blurred, a Gaussian whose σ is this share of the frame's height (the same look at every size)
    Blur(f32),
    /// None: the subject's colour with the mask as the frame's alpha (straight), every other pixel alpha 0
    Clear,
}

/// The crop square around box `b` (frame pixels: left, top, right, bottom) on a `w` × `h` frame: left, top, side.
/// [`MARGIN`] times the box's larger side, centred on it, moved into the frame where it fits (more of the picture,
/// the box still inside); None for an empty box or one off the frame.
pub fn crop(b: [f32; 4], w: u32, h: u32) -> Option<[f32; 3]> {
    let (fw, fh) = (w as f32, h as f32);
    let ok = b[2] - b[0] >= 1.0 && b[3] - b[1] >= 1.0;
    if !ok || b[2] <= 0.0 || b[3] <= 0.0 || b[0] >= fw || b[1] >= fh {
        return None;
    }
    let s = (b[2] - b[0]).max(b[3] - b[1]) * MARGIN;
    let at = |a: f32, z: f32, f: f32| match s <= f {
        true => ((a + z - s) / 2.0).clamp(0.0, f - s),
        false => (a + z - s) / 2.0,
    };
    Some([at(b[0], b[2], fw), at(b[1], b[3], fh), s])
}

/// The pass for `w` × `h` frames of one format. One `mask` and `over` per frame. Memory: a frame copy, alpha (4 bytes
/// a pixel), a frame-sized still, the grid (three 384² RGBA32F), the network's input and output, a few small buffers.
pub struct Matte {
    cx: Ctx,
    net: seg::Net,
    back: Back,
    /// cut, keep, gfi, gfa, gfb, alpha, down, bh, bv, cover, fgbg; over (per frame format)
    pp: [wgpu::ComputePipeline; 11],
    op: wgpu::ComputePipeline,
    /// The cut's uniform, the others'.
    cu: wgpu::Buffer,
    ub: wgpu::Buffer,
    nb: wgpu::Buffer,
    prob: wgpu::Buffer,
    /// The frame copy every pass reads.
    src: wgpu::Texture,
    al: wgpu::Texture,
    /// The blur's low-resolution passes; the still covering the frame (both 1 × 1 when unused); the subject's and the
    /// old background's colours near each grid cell; the guided filter's mean coefficients.
    lo: [wgpu::Texture; 2],
    fb: [wgpu::Texture; 2],
    img: wgpu::Texture,
    gr: wgpu::Texture,
    /// Split ([`Matte::split`]): where each mask goes for its `Fit` (the uniform, `gr`, `fb`)
    publ: Option<(wgpu::Buffer, wgpu::Texture, [wgpu::Texture; 2])>,
    /// cut; keep per mask written; gfi per mask; gfa, gfb, alpha, down, bh, bv, fgbg; cover
    bg: Vec<wgpu::BindGroup>,
    ob: crate::Cache,
    /// The still waiting to be scaled into `img` at the first `over` (its bind group keeps it).
    still: Option<wgpu::Texture>,
    smp: wgpu::Sampler,
    /// Network output strides (channel, row, column).
    st: [u32; 3],
    /// Masks written, the last one's crop.
    n: u64,
    prev: Option<[f32; 3]>,
}

impl Matte {
    /// For `w` × `h` frames in `format` (`FORMATS`) with background `back`; the network on `g`'s device through
    /// `stitch::attach` (shared with RAFT and crate track: build it under the host's burn lock).
    pub fn new(
        g: &video::Gpu,
        cx: &Ctx,
        w: u32,
        h: u32,
        format: wgpu::TextureFormat,
        back: Back,
    ) -> Result<Self, String> {
        use wgpu::{
            BindingResource as R, BufferUsages as B, TextureFormat as F, TextureUsages as U,
        };
        let bd = stitch::attach(&g.instance, &g.adapter, &g.device, &g.queue)?;
        let src = include_str!("matte.wgsl");
        let m = [fi(format), 0].map(|i| {
            cx.dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("matte.wgsl"),
                source: wgpu::ShaderSource::Wgsl(
                    src.replace("OUTFMT", ["rgba8unorm", "rgba16float"][i])
                        .into(),
                ),
            })
        });
        let pipe = |e: &str, m: &wgpu::ShaderModule| {
            cx.dev
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(e),
                    layout: None,
                    module: m,
                    entry_point: Some(e),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let pp = [
            "cut", "keep", "gfi", "gfa", "gfb", "alpha", "down", "bh", "bv", "cover", "fgbg",
        ]
        .map(|e| pipe(e, &m[1]));
        let smp = cx.dev.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let n = (seg::SIDE * seg::SIDE) as u64;
        let (cu, ub) = (
            cx.buf(16, B::UNIFORM | B::COPY_DST),
            cx.buf(96, B::UNIFORM | B::COPY_DST | B::COPY_SRC),
        );
        let nb = cx.buf(12 * n, B::STORAGE | B::COPY_SRC);
        // the person's slice of the output may be a view into both classes
        let prob = cx.buf(8 * n, B::STORAGE | B::COPY_DST);
        let mask = [0, 1].map(|_| cx.buf(4 * n, B::STORAGE));
        let reach = cx.buf(4 * n, B::STORAGE);
        let kst = cx.buf(8, B::STORAGE | B::COPY_DST);
        let sv = U::STORAGE_BINDING | U::TEXTURE_BINDING;
        let srct = cx.tex(w, h, 1, format, U::TEXTURE_BINDING | U::COPY_DST);
        let al = cx.tex(w, h, 1, F::R32Float, sv);
        let grid = [0, 1, 2].map(|_| cx.tex(G, G, 1, F::Rgba32Float, sv | U::COPY_SRC));
        let fb = [0, 1].map(|_| cx.tex(G, G, 1, F::Rgba16Float, sv | U::COPY_SRC));
        let (lw, lh) = match back {
            Back::Blur(r) => {
                let d = Self::blur(r, h).0;
                (w.div_ceil(d), h.div_ceil(d))
            }
            _ => (1, 1),
        };
        let lo = [0, 1].map(|_| cx.tex(lw, lh, 1, F::Rgba16Float, sv));
        let (iw, ih) = match back {
            Back::Image(..) => (w, h),
            _ => (1, 1),
        };
        let img = cx.tex(iw, ih, 1, F::Rgba8Unorm, sv);
        let still = match &back {
            Back::Image(px, pw, ph) => Some(Self::upload(cx, px, *pw, *ph)?),
            _ => None,
        };
        let (sv0, alv) = (tv(&srct), tv(&al));
        let gv = grid.each_ref().map(tv);
        let fv = fb.each_ref().map(tv);
        let lv = lo.each_ref().map(tv);
        let mut bg = vec![cx.bind(
            &pp[0],
            &[
                (0, cu.as_entire_binding()),
                (1, R::TextureView(&sv0)),
                (2, R::Sampler(&smp)),
                (3, nb.as_entire_binding()),
            ],
        )];
        for i in 0..2 {
            bg.push(cx.bind(
                &pp[1],
                &[
                    (4, ub.as_entire_binding()),
                    (5, prob.as_entire_binding()),
                    (6, mask[1 - i].as_entire_binding()),
                    (7, reach.as_entire_binding()),
                    (8, mask[i].as_entire_binding()),
                    (9, kst.as_entire_binding()),
                ],
            ));
        }
        for mk in &mask {
            bg.push(cx.bind(
                &pp[2],
                &[
                    (10, ub.as_entire_binding()),
                    (11, R::TextureView(&sv0)),
                    (12, R::Sampler(&smp)),
                    (13, mk.as_entire_binding()),
                    (14, R::TextureView(&gv[0])),
                ],
            ));
        }
        bg.push(cx.bind(
            &pp[3],
            &[(15, R::TextureView(&gv[0])), (16, R::TextureView(&gv[1]))],
        ));
        bg.push(cx.bind(
            &pp[4],
            &[(17, R::TextureView(&gv[1])), (18, R::TextureView(&gv[2]))],
        ));
        bg.push(cx.bind(
            &pp[5],
            &[
                (19, ub.as_entire_binding()),
                (20, R::TextureView(&sv0)),
                (21, R::TextureView(&gv[2])),
                (22, R::TextureView(&alv)),
            ],
        ));
        bg.push(cx.bind(
            &pp[6],
            &[
                (23, ub.as_entire_binding()),
                (24, R::TextureView(&sv0)),
                (25, R::TextureView(&alv)),
                (26, R::TextureView(&lv[0])),
            ],
        ));
        for (i, e) in [(7, (0, 1)), (8, (1, 0))] {
            bg.push(cx.bind(
                &pp[i],
                &[
                    (27, ub.as_entire_binding()),
                    (28, R::TextureView(&lv[e.0])),
                    (29, R::TextureView(&lv[e.1])),
                ],
            ));
        }
        bg.push(cx.bind(
            &pp[10],
            &[
                (40, R::TextureView(&gv[0])),
                (41, R::TextureView(&gv[2])),
                (42, R::TextureView(&fv[0])),
                (43, R::TextureView(&fv[1])),
            ],
        ));
        if let Some(s) = &still {
            bg.push(cx.bind(
                &pp[9],
                &[
                    (30, R::TextureView(&tv(s))),
                    (31, R::Sampler(&smp)),
                    (32, R::TextureView(&tv(&img))),
                ],
            ));
        }
        Ok(Self {
            net: seg::Net::new(&bd, false)?,
            op: pipe("over", &m[0]),
            back,
            pp,
            cu,
            ub,
            nb,
            prob,
            src: srct,
            al,
            lo,
            fb,
            img,
            gr: grid[2].clone(),
            publ: None,
            bg,
            ob: None,
            still,
            smp,
            st: [0; 3],
            n: 0,
            prev: None,
            cx: cx.clone(),
        })
    }

    /// The still as a texture, halved until it fits the device.
    fn upload(cx: &Ctx, px: &[u8], pw: u32, ph: u32) -> Result<wgpu::Texture, String> {
        let (mut px, mut w, mut h) = (px.to_vec(), pw, ph);
        if px.len() != (4 * w * h) as usize || w == 0 || h == 0 {
            return Err(format!(
                "background still: {} bytes for {w} × {h}",
                px.len()
            ));
        }
        while w.max(h) > cx.dev.limits().max_texture_dimension_2d {
            let (nw, nh) = (w / 2, h / 2);
            px = (0..nw * nh * 4)
                .map(|i| {
                    let (c, x, y) = (i % 4, i / 4 % nw, i / 4 / nw);
                    let p = |dx, dy| px[(4 * ((2 * y + dy) * w + 2 * x + dx) + c) as usize] as u32;
                    ((p(0, 0) + p(1, 0) + p(0, 1) + p(1, 1) + 2) / 4) as u8
                })
                .collect();
            (w, h) = (nw, nh);
        }
        let t = cx.tex(
            w,
            h,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        cx.q.write_texture(
            t.as_image_copy(),
            &px,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * w),
                rows_per_image: None,
            },
            crate::whole(&t),
        );
        Ok(t)
    }

    /// The blur of share `r` on frames `h` high: frame pixels per low-resolution pixel (σ there 2 to 4 pixels, at most
    /// 32 to a side), Gaussian taps each side (3 σ), σ in low-resolution pixels.
    fn blur(r: f32, h: u32) -> (u32, u32, f32) {
        let s = (r * h as f32).max(0.3);
        let d = ((s / 2.0).floor() as u32).clamp(1, 32);
        let l = s / d as f32;
        (d, (3.0 * l).ceil() as u32, l)
    }

    /// Records the copy of frame `f` (this size and format; `COPY_SRC`) and the subject's mask for it from box `b`
    /// (frame pixels: left, top, right, bottom; None: no subject, all background): the crop, then `sub` submits the
    /// work recorded so far (the frame and the crop) so the network can run on it, then the mask's passes into
    /// `enc`. A failing network run is an error.
    pub fn mask(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        f: &wgpu::Texture,
        b: Option<[f32; 4]>,
        sub: &mut dyn FnMut(&mut wgpu::CommandEncoder),
    ) -> Result<(), String> {
        let c = self.cut(enc, f, b);
        if c.is_some() {
            sub(enc);
            let (r, st) = self.net.run()?;
            let span = 4 * (st[1] + (st[2] + st[3]) * (seg::SIDE - 1) + 1) as u64;
            if span > self.prob.size() {
                return Err(format!("segmentation output strides {st:?}"));
            }
            enc.copy_buffer_to_buffer(&r.buffer, r.offset, &self.prob, 0, span);
            self.st = [st[1], st[2], st[3]];
        }
        self.fit(enc, f, c);
        Ok(())
    }

    /// Records the frame's copy and, with a box on the frame, the network's input cut around it; the box and its crop.
    fn cut(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        f: &wgpu::Texture,
        b: Option<[f32; 4]>,
    ) -> Option<([f32; 4], [f32; 3])> {
        enc.copy_texture_to_texture(f.as_image_copy(), self.src.as_image_copy(), crate::whole(f));
        let c = b.and_then(|b| crop(b, f.width(), f.height()).map(|c| (b, c)))?;
        let side = seg::SIDE;
        let k = (c.1[2] / side as f32).ceil().clamp(1.0, 8.0);
        let u = [c.1[0], c.1[1], c.1[2], k];
        self.cx
            .q
            .write_buffer(&self.cu, 0, bytemuck::cast_slice(&u));
        run(enc, &self.pp[0], &self.bg[0], side, side);
        let r = self.net.io.resource();
        enc.copy_buffer_to_buffer(&self.nb, 0, &r.buffer, r.offset, self.nb.size());
        Some(c)
    }

    /// Records the mask's passes on the network's output (box and crop `c`; None: alpha 0).
    fn fit(
        &mut self,
        enc: &mut wgpu::CommandEncoder,
        f: &wgpu::Texture,
        c: Option<([f32; 4], [f32; 3])>,
    ) {
        let mut u = [0u32; 24];
        let fl = |v: &mut [u32], x: &[f32]| v.iter_mut().zip(x).for_each(|(a, b)| *a = b.to_bits());
        if let Some((b, c)) = c {
            fl(&mut u[0..4], &[c[0], c[1], c[2], 1.0]);
            let n = seg::SIDE as f32 / c[2];
            let bx = [b[0] - c[0], b[1] - c[1], b[2] - c[0], b[3] - c[1]].map(|v| v * n);
            fl(&mut u[8..12], &bx);
            if let Some(p) = self.prev {
                fl(&mut u[4..8], &[p[0], p[1], p[2], 1.0]);
            }
        }
        u[12..15].copy_from_slice(&self.st);
        match &self.back {
            Back::Color(c) => {
                let l = c.map(|v| srgb(v as f32 / 255.0));
                fl(&mut u[16..20], &[l[0], l[1], l[2], 1.0]);
            }
            Back::Image(..) => u[20] = 1,
            Back::Blur(r) => {
                let (d, n, s) = Self::blur(*r, f.height());
                u[20..24].copy_from_slice(&[2, d, n, s.to_bits()]);
            }
            Back::Clear => u[20] = 3,
        }
        self.cx
            .q
            .write_buffer(&self.ub, 0, bytemuck::cast_slice(&u));
        if c.is_some() {
            let i = (self.n % 2) as usize;
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&self.pp[1]);
            p.set_bind_group(0, &self.bg[1 + i], &[]);
            p.dispatch_workgroups(1, 1, 1);
            drop(p);
            run(enc, &self.pp[2], &self.bg[3 + i], G, G);
            run(enc, &self.pp[3], &self.bg[5], G, G);
            run(enc, &self.pp[4], &self.bg[6], G, G);
            run(enc, &self.pp[10], &self.bg[11], G, G);
            self.n += 1;
        }
        match &self.publ {
            // each frame fits it itself (`Fit`): the crop and the grids change together, in one submit
            Some((u, g, fb)) => {
                enc.copy_buffer_to_buffer(&self.ub, 0, u, 0, 96);
                if c.is_some() {
                    for (a, b) in [(&self.gr, g)].into_iter().chain(self.fb.iter().zip(fb)) {
                        enc.copy_texture_to_texture(
                            a.as_image_copy(),
                            b.as_image_copy(),
                            crate::whole(a),
                        );
                    }
                }
            }
            None => run(enc, &self.pp[5], &self.bg[7], f.width(), f.height()),
        }
        self.prev = c.map(|c| c.1);
    }

    /// Records the background behind the subject into frame `f` (the one `mask` took; `STORAGE_BINDING`).
    pub fn over(&mut self, enc: &mut wgpu::CommandEncoder, f: &wgpu::Texture) {
        use wgpu::BindingResource as R;
        if self.still.take().is_some() {
            run(enc, &self.pp[9], &self.bg[12], f.width(), f.height());
        }
        if matches!(self.back, Back::Blur(_)) {
            let (lw, lh) = (self.lo[0].width(), self.lo[0].height());
            run(enc, &self.pp[6], &self.bg[8], lw, lh);
            run(enc, &self.pp[7], &self.bg[9], lw, lh);
            run(enc, &self.pp[8], &self.bg[10], lw, lh);
        }
        let (cx, p, ub, src, al, lo, img, smp, fb) = (
            &self.cx,
            &self.op,
            &self.ub,
            &self.src,
            &self.al,
            &self.lo[0],
            &self.img,
            &self.smp,
            &self.fb,
        );
        let bg = crate::cached(&mut self.ob, f, || {
            cx.bind(
                p,
                &[
                    (33, ub.as_entire_binding()),
                    (34, R::TextureView(&tv(src))),
                    (35, R::TextureView(&tv(al))),
                    (36, R::TextureView(&tv(lo))),
                    (37, R::TextureView(&tv(img))),
                    (38, R::Sampler(smp)),
                    (39, R::TextureView(&tv(f))),
                    (44, R::TextureView(&tv(&fb[0]))),
                    (45, R::TextureView(&tv(&fb[1]))),
                ],
            )
        });
        run(enc, p, bg, f.width(), f.height());
    }

    /// For the exporter on a flat output: the subject's box at output frame k, time t (frame pixels), the background
    /// behind them on every frame. A failing network run panics, which fails the job.
    pub fn hook(
        mut self,
        mut subj: impl FnMut(u64, f64) -> Option<[f32; 4]> + Send + 'static,
    ) -> export::Hook {
        Box::new(move |x: export::Fx| {
            let b = subj(x.k, x.t);
            (self.mask(x.enc, x.tex, b, x.sub)).unwrap_or_else(|e| panic!("background: {e}"));
            self.over(x.enc, x.tex)
        })
    }

    /// For a live output: from now on `mask` publishes each mask (and records no alpha of its own), and the [`Fit`]
    /// returned applies the newest one to each frame of this size and format, on a thread that never waits for the
    /// network.
    pub fn split(&mut self) -> Fit {
        use wgpu::{
            BindingResource as R, BufferUsages as B, TextureFormat as F, TextureUsages as U,
        };
        let (cx, w, h) = (&self.cx, self.src.width(), self.src.height());
        let pu = cx.buf(96, B::UNIFORM | B::COPY_SRC | B::COPY_DST);
        let pg = cx.tex(G, G, 1, F::Rgba32Float, U::TEXTURE_BINDING | U::COPY_DST);
        let pf = [0, 1].map(|_| cx.tex(G, G, 1, F::Rgba16Float, U::TEXTURE_BINDING | U::COPY_DST));
        let ub = cx.buf(96, B::UNIFORM | B::COPY_DST);
        let src = cx.tex(w, h, 1, self.src.format(), U::TEXTURE_BINDING | U::COPY_DST);
        let al = cx.tex(
            w,
            h,
            1,
            F::R32Float,
            U::STORAGE_BINDING | U::TEXTURE_BINDING,
        );
        let pp = [5, 6, 7, 8].map(|i| self.pp[i].clone());
        let ba = cx.bind(
            &pp[0],
            &[
                (19, ub.as_entire_binding()),
                (20, R::TextureView(&tv(&src))),
                (21, R::TextureView(&tv(&pg))),
                (22, R::TextureView(&tv(&al))),
            ],
        );
        let (lo, bl) = low(cx, &pp, &ub, &src, &al, 0);
        self.publ = Some((pu.clone(), pg, pf.clone()));
        Fit {
            img: cx.tex(1, 1, 1, F::Rgba8Unorm, U::TEXTURE_BINDING),
            cx: cx.clone(),
            op: self.op.clone(),
            smp: self.smp.clone(),
            pp,
            pu,
            pf,
            ub,
            src,
            al,
            lo,
            d: 0,
            ba,
            bl,
            ob: None,
        }
    }
}

/// The frame's half of a split matte ([`Matte::split`]): each frame takes the newest mask published (the guided
/// filter's coefficients on a recent frame, in that frame's crop) on its own colours, so an edge that moved a little
/// since follows the picture; then a background behind the subject, or none ([`Back::Clear`]). Cheap passes only:
/// nothing here waits for the network. Record `over` once a `mask` was submitted: until then the published crop is
/// empty, the whole frame background.
pub struct Fit {
    cx: Ctx,
    /// alpha, down, bh, bv; over
    pp: [wgpu::ComputePipeline; 4],
    op: wgpu::ComputePipeline,
    /// What `mask` publishes (its uniform; the subject's and the old background's colours) and the frame's uniform:
    /// the published crop, this frame's background.
    pu: wgpu::Buffer,
    pf: [wgpu::Texture; 2],
    ub: wgpu::Buffer,
    src: wgpu::Texture,
    al: wgpu::Texture,
    /// The blur's low-resolution passes for `d` frame pixels a pixel (0: no blur, 1 × 1); a still is not offered.
    lo: [wgpu::Texture; 2],
    d: u32,
    img: wgpu::Texture,
    smp: wgpu::Sampler,
    /// alpha; down, bh, bv (made with `lo`)
    ba: wgpu::BindGroup,
    bl: [wgpu::BindGroup; 3],
    ob: crate::Cache,
}

/// [`Fit`]'s low-resolution pictures for a blur of `d` frame pixels a pixel (0: none, 1 × 1) and their passes' bind
/// groups (down, bh, bv).
fn low(
    cx: &Ctx,
    pp: &[wgpu::ComputePipeline; 4],
    ub: &wgpu::Buffer,
    src: &wgpu::Texture,
    al: &wgpu::Texture,
    d: u32,
) -> ([wgpu::Texture; 2], [wgpu::BindGroup; 3]) {
    use wgpu::BindingResource as R;
    let (lw, lh) = match d {
        0 => (1, 1),
        d => (src.width().div_ceil(d), src.height().div_ceil(d)),
    };
    let u = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
    let lo = [0, 1].map(|_| cx.tex(lw, lh, 1, wgpu::TextureFormat::Rgba16Float, u));
    let lv = lo.each_ref().map(tv);
    let bl = [
        cx.bind(
            &pp[1],
            &[
                (23, ub.as_entire_binding()),
                (24, R::TextureView(&tv(src))),
                (25, R::TextureView(&tv(al))),
                (26, R::TextureView(&lv[0])),
            ],
        ),
        cx.bind(
            &pp[2],
            &[
                (27, ub.as_entire_binding()),
                (28, R::TextureView(&lv[0])),
                (29, R::TextureView(&lv[1])),
            ],
        ),
        cx.bind(
            &pp[3],
            &[
                (27, ub.as_entire_binding()),
                (28, R::TextureView(&lv[1])),
                (29, R::TextureView(&lv[0])),
            ],
        ),
    ];
    (lo, bl)
}

impl Fit {
    /// Records the newest published mask fitted to frame `f` (the split matte's size and format; `COPY_SRC`,
    /// `STORAGE_BINDING`) with background `b` behind the subject, into `f` (a still shows none here).
    pub fn over(&mut self, enc: &mut wgpu::CommandEncoder, f: &wgpu::Texture, b: &Back) {
        use wgpu::BindingResource as R;
        let (w, h) = (f.width(), f.height());
        let mut u = [0u32; 8];
        let d = match b {
            Back::Color(c) => {
                let l = c.map(|v| srgb(v as f32 / 255.0));
                u[..4].copy_from_slice(&[l[0], l[1], l[2], 1.0].map(f32::to_bits));
                0
            }
            Back::Blur(r) => {
                let (d, n, s) = Matte::blur(*r, h);
                u[4..].copy_from_slice(&[2, d, n, s.to_bits()]);
                d
            }
            Back::Clear | Back::Image(..) => {
                u[4] = 3;
                0
            }
        };
        if d != self.d {
            (self.lo, self.bl) = low(&self.cx, &self.pp, &self.ub, &self.src, &self.al, d);
            (self.d, self.ob) = (d, None);
        }
        // this frame's background, then the crop as published (a write lands at the submit, before the copy)
        let cx = &self.cx;
        cx.q.write_buffer(&self.ub, 64, bytemuck::cast_slice(&u));
        enc.copy_buffer_to_buffer(&self.pu, 0, &self.ub, 0, 64);
        enc.copy_texture_to_texture(f.as_image_copy(), self.src.as_image_copy(), crate::whole(f));
        run(enc, &self.pp[0], &self.ba, w, h);
        if d > 0 {
            let (lw, lh) = (self.lo[0].width(), self.lo[0].height());
            for (p, g) in self.pp[1..].iter().zip(&self.bl) {
                run(enc, p, g, lw, lh);
            }
        }
        let (p, ub, src, al, lo, img, smp, pf) = (
            &self.op,
            &self.ub,
            &self.src,
            &self.al,
            &self.lo[0],
            &self.img,
            &self.smp,
            &self.pf,
        );
        let bg = crate::cached(&mut self.ob, f, || {
            cx.bind(
                p,
                &[
                    (33, ub.as_entire_binding()),
                    (34, R::TextureView(&tv(src))),
                    (35, R::TextureView(&tv(al))),
                    (36, R::TextureView(&tv(lo))),
                    (37, R::TextureView(&tv(img))),
                    (38, R::Sampler(smp)),
                    (39, R::TextureView(&tv(f))),
                    (44, R::TextureView(&tv(&pf[0]))),
                    (45, R::TextureView(&tv(&pf[1]))),
                ],
            )
        });
        run(enc, p, bg, w, h);
    }
}

/// sRGB-encoded `v` in linear light.
fn srgb(v: f32) -> f32 {
    match v <= 0.04045 {
        true => v / 12.92,
        false => ((v + 0.055) / 1.055).powf(2.4),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FORMATS;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    /// The crop: centred, `MARGIN` times the box's larger side, moved into the frame where it fits, centred on the box
    /// where it doesn't; none for an empty box or one off the frame. A subject half a 1080p frame high gets 8.5
    /// network pixels across a 30 px gap (a smaller one more per frame pixel: the crop follows the box).
    #[test]
    fn crop_box() {
        assert_eq!(
            crop([900.0, 300.0, 1000.0, 700.0], 1920, 1080),
            Some([700.0, 250.0, 500.0])
        );
        assert_eq!(
            crop([10.0, 650.0, 110.0, 1050.0], 1920, 1080),
            Some([0.0, 580.0, 500.0])
        );
        assert_eq!(
            crop([400.0, 0.0, 1000.0, 1080.0], 1920, 1080),
            Some([25.0, -135.0, 1350.0])
        );
        for b in [
            [5.0, 5.0, 5.5, 50.0],
            [-50.0, 10.0, -1.0, 50.0],
            [10.0, 100.0, 50.0, 150.0],
        ] {
            assert_eq!(crop(b, 100, 100), None, "{b:?}");
        }
        let half = crop([860.0, 270.0, 1060.0, 810.0], 1920, 1080).unwrap();
        let gap = 30.0 * seg::SIDE as f32 / half[2];
        assert!((gap - 8.53).abs() < 0.01, "{gap}");
    }

    /// One device for the GPU tests, one test at a time.
    fn gpu() -> (MutexGuard<'static, ()>, &'static video::Gpu, Ctx) {
        static G: OnceLock<(Mutex<()>, video::Gpu, Ctx)> = OnceLock::new();
        let (m, g, cx) = G.get_or_init(|| {
            let g = video::Gpu::new().expect("GPU");
            let cx = Ctx::new(&g.device, &g.queue);
            (Mutex::new(()), g, cx)
        });
        (m.lock().unwrap_or_else(|e| e.into_inner()), g, cx.clone())
    }

    const W: u32 = 640;
    const H: u32 = 360;
    /// The subject: an ellipse (centre, semi-axes) and its box; a gap inside its outline (an arm on the hip; it opens
    /// and closes over time) and a narrow one (8 px, 6 network pixels: under the guided filter's window), another
    /// person within the box's loose gate but apart from the subject, one beyond it.
    const SUBJ: ([f32; 2], [f32; 2]) = ([320.0, 190.0], [45.0, 105.0]);
    const BOX: [f32; 4] = [275.0, 85.0, 365.0, 295.0];
    const GAP: ([f32; 2], f32) = ([335.0, 170.0], 14.0);
    const SLIT: ([f32; 2], f32) = ([305.0, 245.0], 4.0);
    const OTHERS: [([f32; 2], f32); 2] = [([255.0, 120.0], 12.0), ([215.0, 250.0], 18.0)];
    const SKIN: [u8; 3] = [217, 191, 153];

    /// Signed distance (frame pixels, positive inside) to the people at `p`, the gap open or not.
    fn people(p: [f32; 2], gap: bool) -> f32 {
        let d = |c: [f32; 2], r: f32| r - ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt();
        let (c, a) = SUBJ;
        let e = ((p[0] - c[0]) / a[0]).hypot((p[1] - c[1]) / a[1]);
        let mut s = ((1.0 - e) * a[0].min(a[1])).min(-d(SLIT.0, SLIT.1));
        if gap {
            s = s.min(-d(GAP.0, GAP.1));
        }
        OTHERS.iter().fold(s, |s, o| s.max(d(o.0, o.1)))
    }

    /// The frame: the people in skin over `bg(x, y)`.
    fn frame(cx: &Ctx, gap: bool, bg: impl Fn(u32, u32) -> [u8; 3]) -> wgpu::Texture {
        use wgpu::TextureUsages as U;
        let t = cx.tex(
            W,
            H,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            U::TEXTURE_BINDING | U::STORAGE_BINDING | U::COPY_SRC | U::COPY_DST,
        );
        let px: Vec<u8> = (0..W * H)
            .flat_map(|i| {
                let (x, y) = (i % W, i / W);
                let c = match people([x as f32 + 0.5, y as f32 + 0.5], gap) > 0.0 {
                    true => SKIN,
                    false => bg(x, y),
                };
                [c[0], c[1], c[2], 255]
            })
            .collect();
        cx.q.write_texture(
            t.as_image_copy(),
            &px,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * W),
                rows_per_image: None,
            },
            crate::whole(&t),
        );
        t
    }

    /// The network's output as it would be: person 0.97, else 0.03, soft over a network pixel at the outlines (`none`:
    /// nobody found).
    fn prob(gap: bool, none: bool) -> Vec<f32> {
        let c = crop(BOX, W, H).unwrap();
        let n = seg::SIDE;
        (0..n * n)
            .map(|i| {
                let k = c[2] / n as f32;
                let p = [(i % n) as f32 + 0.5, (i / n) as f32 + 0.5].map(|v| v * k);
                let s = people([c[0] + p[0], c[1] + p[1]], gap) / k;
                match none {
                    true => 0.03,
                    false => (0.5 + s / 2.0).clamp(0.03, 0.97),
                }
            })
            .collect()
    }

    /// One frame through the pass with `p` in place of the network's output; the frame's pixels after it.
    fn step(cx: &Ctx, m: &mut Matte, f: &wgpu::Texture, b: Option<[f32; 4]>, p: &[f32]) -> Vec<u8> {
        let mut e = cx.dev.create_command_encoder(&Default::default());
        let c = m.cut(&mut e, f, b);
        cx.q.write_buffer(&m.prob, 0, bytemuck::cast_slice(p));
        m.st = [0, seg::SIDE, 1];
        m.fit(&mut e, f, c);
        m.over(&mut e, f);
        cx.q.submit([e.finish()]);
        stitch::read_texture(&cx.dev, &cx.q, f)
    }

    fn at(px: &[u8], x: u32, y: u32) -> [u8; 3] {
        let i = 4 * (y * W + x) as usize;
        [px[i], px[i + 1], px[i + 2]]
    }

    fn near(a: [u8; 3], b: [u8; 3], t: i32) -> bool {
        a.iter()
            .zip(b)
            .all(|(a, b)| (*a as i32 - b as i32).abs() <= t)
    }

    const BLUE: [u8; 3] = [26, 38, 77];
    const RED: [u8; 3] = [255, 0, 0];

    /// The subject's region on a synthetic frame (Color): the subject kept, the gaps inside its outline background (the
    /// narrow one too), the other people (one inside the box's loose gate, apart from the subject; one beyond it)
    /// background; without a box the whole frame. Then the gap opening on a frame after one without it (smoothing over
    /// time): background on that very frame, every pixel more than 5 px inside its edge under 1 % alpha; it closing
    /// again: the subject at once; a frame where the network finds nobody holds the last mask.
    #[test]
    fn region_and_gap() {
        let (_l, g, cx) = gpu();
        let mut m = Matte::new(g, &cx, W, H, FORMATS[0], Back::Color(RED)).unwrap();
        let f = frame(&cx, true, |_, _| BLUE);
        let px = step(&cx, &mut m, &f, Some(BOX), &prob(true, false));
        let body = at(&px, 320, 250);
        assert!(near(body, SKIN, 2), "the subject: {body:?}");
        // alpha there in linear light (the colour behind has no green): under 5 %
        let slit = at(&px, SLIT.0[0] as u32, SLIT.0[1] as u32);
        let a = srgb(slit[1] as f32 / 255.0) / srgb(SKIN[1] as f32 / 255.0);
        assert!(
            slit[0] >= 250 && a < 0.05,
            "the narrow gap: {slit:?}, alpha {a:.3}"
        );
        for (c, _) in [
            (GAP.0, 0.0),
            (OTHERS[0].0, 0.0),
            (OTHERS[1].0, 0.0),
            ([40.0, 40.0], 0.0),
        ] {
            let v = at(&px, c[0] as u32, c[1] as u32);
            assert!(near(v, RED, 2), "{c:?}: {v:?}");
        }
        let f = frame(&cx, true, |_, _| BLUE);
        let px = step(&cx, &mut m, &f, None, &prob(true, false));
        assert!(near(at(&px, 320, 250), RED, 2), "no box: all background");

        // over time: no gap, then the gap opening, then closing; the network missing the subject
        let mut m = Matte::new(g, &cx, W, H, FORMATS[0], Back::Color(RED)).unwrap();
        for gap in [false, false, true] {
            let f = frame(&cx, gap, |_, _| BLUE);
            let px = step(&cx, &mut m, &f, Some(BOX), &prob(gap, false));
            let (c, r) = GAP;
            // open: alpha in linear light (the colour behind has no green) under 1 %; closed: the subject
            let mut worst = 0f32;
            for y in (c[1] - r) as u32..(c[1] + r) as u32 {
                for x in (c[0] - r) as u32..(c[0] + r) as u32 {
                    let d = (x as f32 + 0.5 - c[0]).hypot(y as f32 + 0.5 - c[1]);
                    if d < r - 5.0 {
                        let v = at(&px, x, y);
                        worst = worst.max(match gap {
                            true => srgb(v[1] as f32 / 255.0) / srgb(SKIN[1] as f32 / 255.0),
                            false => v[1].abs_diff(SKIN[1]) as f32 / 255.0,
                        });
                    }
                }
            }
            let ok = if gap { 0.01 } else { 3.0 / 255.0 };
            assert!(worst <= ok, "gap {gap}: {worst:.4} inside it");
        }
        let f = frame(&cx, false, |_, _| BLUE);
        let px = step(&cx, &mut m, &f, Some(BOX), &prob(false, false));
        assert!(
            near(at(&px, GAP.0[0] as u32, GAP.0[1] as u32), SKIN, 2),
            "closed again"
        );
        let f = frame(&cx, false, |_, _| BLUE);
        let px = step(&cx, &mut m, &f, Some(BOX), &prob(false, true));
        assert!(
            near(at(&px, 320, 250), SKIN, 2),
            "a missed frame holds the last mask"
        );
    }

    /// A 10-bit export's frame (`Rgba16Float`): the subject kept to the half float, the colour behind him.
    #[test]
    fn deep() {
        let (_l, g, cx) = gpu();
        use wgpu::TextureUsages as U;
        let fmt = FORMATS[1];
        let f = cx.tex(
            W,
            H,
            1,
            fmt,
            U::TEXTURE_BINDING | U::STORAGE_BINDING | U::COPY_SRC | U::COPY_DST,
        );
        // half floats of values in 0..1 (normal or zero, no rounding needed for these)
        let h = |v: f32| match v {
            0.0 => 0u16,
            v => {
                let (e, m) = (
                    v.log2().floor() as i32,
                    v / 2f32.powi(v.log2().floor() as i32) - 1.0,
                );
                (((e + 15) as u16) << 10) | (m * 1024.0).round() as u16
            }
        };
        let skin = [0.75f32, 0.5, 0.25];
        let px: Vec<u16> = (0..W * H)
            .flat_map(|i| {
                let p = [(i % W) as f32 + 0.5, (i / W) as f32 + 0.5];
                let c = if people(p, true) > 0.0 {
                    skin
                } else {
                    [0.125, 0.25, 0.5]
                };
                [h(c[0]), h(c[1]), h(c[2]), h(1.0)]
            })
            .collect();
        cx.q.write_texture(
            f.as_image_copy(),
            bytemuck::cast_slice(&px),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8 * W),
                rows_per_image: None,
            },
            crate::whole(&f),
        );
        let mut m = Matte::new(g, &cx, W, H, fmt, Back::Color([0, 0, 255])).unwrap();
        let o: Vec<u16> =
            bytemuck::pod_collect_to_vec(&step(&cx, &mut m, &f, Some(BOX), &prob(true, false)));
        let v = |x: u32, y: u32| [0, 1, 2].map(|c| o[(4 * (y * W + x) + c) as usize]);
        // within 2 units in the last place
        let ok = |a: [u16; 3], b: [f32; 3]| a.iter().zip(b.map(h)).all(|(a, b)| a.abs_diff(b) <= 2);
        assert!(ok(v(320, 250), skin), "the subject: {:?}", v(320, 250));
        assert!(
            ok(v(40, 40), [0.0, 0.0, 1.0]),
            "the colour: {:?}",
            v(40, 40)
        );
        let gap = v(GAP.0[0] as u32, GAP.0[1] as u32);
        assert!(ok(gap, [0.0, 0.0, 1.0]), "the gap: {gap:?}");
    }

    /// The backgrounds behind the subject on a synthetic frame: a still (4:1, scaled to cover the frame, centred, so
    /// its middle shows) and the blur (vertical stripes, black and white every 4 px, come out their mean in linear
    /// light, also just beside the subject: no halo of the subject's colour); the subject kept in both.
    #[test]
    fn backgrounds() {
        let (_l, g, cx) = gpu();
        let (iw, ih) = (400u32, 100u32);
        let still: Vec<u8> = (0..iw * ih)
            .flat_map(|i| [((i % iw) * 255 / (iw - 1)) as u8, 0, 255, 255])
            .collect();
        let mut m = Matte::new(g, &cx, W, H, FORMATS[0], Back::Image(still, iw, ih)).unwrap();
        let f = frame(&cx, true, |_, _| BLUE);
        let px = step(&cx, &mut m, &f, Some(BOX), &prob(true, false));
        assert!(near(at(&px, 320, 250), SKIN, 2));
        let s = (W as f32 / iw as f32).max(H as f32 / ih as f32);
        for x in [10u32, 320, 630] {
            let u = (x as f32 + 0.5 - W as f32 / 2.0) / s + iw as f32 / 2.0 - 0.5;
            let want = (u * 255.0 / (iw - 1) as f32).round() as u8;
            let v = at(&px, x, 30);
            assert!(
                near(v, [want, 0, 255], 3),
                "still at x {x}: {v:?}, not {want}"
            );
        }

        let mut m = Matte::new(g, &cx, W, H, FORMATS[0], Back::Blur(0.03)).unwrap();
        let stripes = |x: u32, _| [if (x / 4).is_multiple_of(2) { 0 } else { 255 }; 3];
        let f = frame(&cx, true, stripes);
        let px = step(&cx, &mut m, &f, Some(BOX), &prob(true, false));
        assert!(near(at(&px, 320, 250), SKIN, 2));
        // linear ½, encoded
        let mean = 188;
        for (x, y) in [
            (100, 300),
            (40, 40),
            (BOX[2] as u32 + 14, 190),
            (BOX[0] as u32 - 14, 230),
        ] {
            let v = at(&px, x, y);
            assert!(near(v, [mean; 3], 10), "blur at ({x}, {y}): {v:?}");
        }
    }

    fn alpha(px: &[u8], x: u32, y: u32) -> u8 {
        px[4 * (y * W + x) as usize + 3]
    }

    /// No background (`Clear`, OBS's transparency): the subject opaque in its own colour, its outline within a pixel or
    /// two of the picture's (alpha 255 four pixels in, under 2 % four pixels out); the gaps inside it, the other people
    /// and the rest alpha 0 with the frame's own colour (straight alpha), the narrow gap under 5 %.
    #[test]
    fn clear() {
        let (_l, g, cx) = gpu();
        let mut m = Matte::new(g, &cx, W, H, FORMATS[0], Back::Clear).unwrap();
        let f = frame(&cx, true, |_, _| BLUE);
        let px = step(&cx, &mut m, &f, Some(BOX), &prob(true, false));
        let (c, r) = SUBJ;
        for (x, y) in [(320, 250), ((c[0] + r[0] - 4.0) as u32, c[1] as u32)] {
            let (v, a) = (at(&px, x, y), alpha(&px, x, y));
            assert!(
                near(v, SKIN, 2) && a == 255,
                "the subject at ({x}, {y}): {v:?} {a}"
            );
        }
        let a = alpha(&px, (c[0] + r[0] + 4.0) as u32, c[1] as u32);
        assert!(a <= 5, "beyond the outline: {a}");
        for (p, c) in [
            (GAP.0, BLUE),
            (OTHERS[0].0, SKIN),
            (OTHERS[1].0, SKIN),
            ([40.0, 40.0], BLUE),
        ] {
            let (x, y) = (p[0] as u32, p[1] as u32);
            let (v, a) = (at(&px, x, y), alpha(&px, x, y));
            assert!(near(v, c, 2) && a == 0, "{p:?}: {v:?} {a}");
        }
        let a = alpha(&px, SLIT.0[0] as u32, SLIT.0[1] as u32);
        assert!(a <= 13, "the narrow gap: {a}");
    }

    /// `p` in place of the network's output for frame `f` and box `b`, the mask's passes submitted (a split matte
    /// publishes the mask).
    fn publish(cx: &Ctx, m: &mut Matte, f: &wgpu::Texture, b: Option<[f32; 4]>, p: &[f32]) {
        let mut e = cx.dev.create_command_encoder(&Default::default());
        let c = m.cut(&mut e, f, b);
        cx.q.write_buffer(&m.prob, 0, bytemuck::cast_slice(p));
        m.st = [0, seg::SIDE, 1];
        m.fit(&mut e, f, c);
        cx.q.submit([e.finish()]);
    }

    /// The live split: what `Fit` makes of a frame with the mask published on it is what the whole pass makes of it,
    /// to the bit, without a background and with the blur (another radius on the next frame: its own low-resolution
    /// pictures); after a mask without a box the frame is all background.
    #[test]
    fn split() {
        let (_l, g, cx) = gpu();
        let stripes = |x: u32, _| [if (x / 4).is_multiple_of(2) { 0 } else { 255 }; 3];
        let p = prob(true, false);
        for b in [Back::Clear, Back::Blur(0.03), Back::Blur(0.01)] {
            let mut whole = Matte::new(g, &cx, W, H, FORMATS[0], b.clone()).unwrap();
            let want = step(&cx, &mut whole, &frame(&cx, true, stripes), Some(BOX), &p);
            let mut m = Matte::new(g, &cx, W, H, FORMATS[0], Back::Clear).unwrap();
            let mut fit = m.split();
            publish(&cx, &mut m, &frame(&cx, true, stripes), Some(BOX), &p);
            let f = frame(&cx, true, stripes);
            let mut e = cx.dev.create_command_encoder(&Default::default());
            fit.over(&mut e, &f, &b);
            cx.q.submit([e.finish()]);
            let got = stitch::read_texture(&cx.dev, &cx.q, &f);
            let off = (want.iter().zip(&got)).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "{b:?}: {off} bytes differ");
            if b == Back::Clear {
                publish(&cx, &mut m, &frame(&cx, true, stripes), None, &p);
                let f = frame(&cx, true, stripes);
                let mut e = cx.dev.create_command_encoder(&Default::default());
                fit.over(&mut e, &f, &b);
                cx.q.submit([e.finish()]);
                let px = stitch::read_texture(&cx.dev, &cx.q, &f);
                assert_eq!(alpha(&px, 320, 250), 0, "no box: all background");
            }
        }
    }
}

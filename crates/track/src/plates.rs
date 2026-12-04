//! Licence plates: our YOLOX-nano plate detector (Megvii's COCO weights fine-tuned on vehicle crops of public plate
//! sets and our own footage, `models/README`) on perspective crops around the vehicles YOLOX finds (COCO car,
//! motorcycle, bus, truck). In 360 footage a plate is a few pixels wide: a crop centred on its vehicle, sampled at the
//! network's side, magnifies it to where the detector finds it, and keeps the cost to a crop per vehicle. Plates come
//! out as [`Region`]s for [`crate::Hide`] and [`crate::Blur`], as faces do. Input: BGR 0..255 without normalisation, as
//! YOLOX's; output per anchor: x, y offsets and log w, h in grid cells, objectness and plate probability (sigmoid
//! applied); anchors of strides 8, 16, 32, row-major.

use crate::{
    Ai, Cam, Crops, Det, In, Job, Norm, Pano, Region, iou,
    privacy::{merge, nms, place},
    read, sphere,
};
use glam::{Vec2, Vec3};
use std::time::Instant;

#[allow(clippy::all, unused)]
pub(crate) mod net {
    include!(concat!(env!("OUT_DIR"), "/model/plates-yolox-nano-256.rs"));
}

/// Network input side (a multiple of 32), crops per run.
pub(crate) const PS: u32 = 256;
const MAX: usize = 8;
pub(crate) const NORM: Norm = Norm {
    a: [255.0; 3],
    b: [0.0; 3],
    bgr: true,
};
/// COCO car, motorcycle, bus, truck.
pub const VEHICLES: [u32; 4] = [2, 3, 5, 7];
/// YOLOX score of a vehicle. Of the plates labelled on the samples a third (26 of 57 by day, 8 of 43 at night) lie only
/// in crops of vehicles scored 0.1 to 0.25: at 0.25, 23 more of 100 stay uncovered (measured with the earlier YOLOv9-t
/// detector at plate score 0.2, tests/footage.rs `plates`), while the regions holding no labelled plate shrink from
/// 24 / 31 / 9 to 7 / 8 / 0 deg² a labelled frame (v606 / v627 / v635). Privacy first: the low end.
const VMIN: f32 = 0.1;
/// A crop's side: its vehicle's larger side times `GROW`, `FMIN`° at least (`PS` over 8° is 1.5 times the pixels of a
/// 7680 wide equirect: finer adds no detail), `FMAX`° at most; `CMAX` crops a frame, the surest vehicles first.
pub(crate) const GROW: f32 = 1.3;
pub(crate) const FMIN: f32 = 8.0;
pub(crate) const FMAX: f32 = 90.0;
pub(crate) const CMAX: usize = 32;
/// A vehicle box inside a surer one (IoU over 0.6: one object) still gets a crop of its own if that crop is under this
/// times the other's side: a van passing within metres is 40° wide, its plate 10 px in its 53° crop and missed there
/// (722 frame 2829), found at 0.60 in the 37° crop of YOLOX's box of the van's rear (IoU 0.67). On the 2,824 frames
/// `plates_flags` searches: 15.07 crops a frame instead of 15.04, 12,872 plates instead of 12,867, that mark covered
/// and its other figures unchanged; `plates_rides` and `plates` unchanged.
pub(crate) const FINER: f32 = 0.75;
/// A plate to hide by itself: the detector is sure of it and it is wide enough to be read. Under the score lie fences,
/// patches of ground, anything rectangular: at 0.1 alone, 57 % of the regions blurred on 43 clips held no plate (flagged
/// by eye, tests/footage.rs `plates_flags`). The width is in pixels of the pano it was found on: of the plates labelled
/// on rides none under 30 px is legible even in part (`plates_rides`), yet in views of the clips the user read some of
/// 14 to 29 px, which a clip's `Hide::plates` takes by repetition (`MANY`), a photo not.
pub(crate) const SURE: f32 = 0.5;
pub(crate) const WIDE: f32 = 30.0;

pub(crate) fn sure(d: &Region, w: u32) -> bool {
    d.score >= SURE && d.size.x * w as f32 / 360.0 >= WIDE
}

/// A ring of crops along the horizon for the plates no vehicle crop holds: a van's front between the rider's legs that
/// the vehicle detector never scores above 0.2 (its plate scores 0.58 to 0.84 in the ring), cars passing within metres.
/// `RING` crops of `RF`° side centred at pitch `RP`°, the median of the sure plates on the reviewed frames (95 % of them
/// lie within its ±11°; only 1.4 % of the ring's crops are 90 % inside a vehicle crop of comparable scale, so none is
/// skipped). A clip searches every other crop, the two halves on alternate frames: half the cost, and a plate seen by
/// the ring alone still gets a detection every 0.1 to 0.2 s. On a levelled pano only: unlevelled, the camera's mount tilts
/// the horizon by 60° on the rides.
const RING: usize = 18;
const RF: f32 = 22.0;
const RP: f32 = -3.0;
/// The widest plate the ring alone may add, degrees (`plates_on`): what it finds that no vehicle crop does is mostly
/// lettering, signs and a van's side. In the user's review of those hits on the rides that may train (2026-12-02),
/// `Hide` hid the ring-only tracks of 11 of the 28 plates and 117 of the 277 no-plates; without the detections wider
/// than this, still all 11 plates and 60 no-plates (4.25°: 10 and 51; a score of 0.8 or more: 4 and 12).
const RW: f32 = 4.5;

/// The ring's crops for a clip's `i`-th searched frame (one half), all of them for a frame by itself (None).
pub fn plate_ring(i: Option<usize>) -> Vec<Cam> {
    (0..RING)
        .filter(|j| i.is_none_or(|i| j % 2 == i % 2))
        .map(|j| {
            let d = crate::dir(360.0 * j as f32 / RING as f32, RP);
            Cam::new(d, Vec3::Z, Vec2::splat((RF / 2.0).to_radians().tan()))
        })
        .collect()
}

/// The crops around vehicles `v` (YOLOX detections; other classes left out): square, upright, centred on each, one per
/// object (a van found as car and truck is one) but where a part of it gets a `FINER` one.
pub fn plate_crops(v: &[Det]) -> Vec<Cam> {
    let mut v: Vec<&Det> = v.iter().filter(|d| VEHICLES.contains(&d.cls)).collect();
    v.sort_by(|a, b| b.score.total_cmp(&a.score));
    let f = |d: &Det| (d.size.max_element() * GROW).clamp(FMIN, FMAX);
    let mut keep: Vec<&Det> = vec![];
    for d in v {
        if keep.len() < CMAX
            && (keep.iter()).all(|k| iou(k.on(), d.on(), false) <= 0.6 || f(d) < FINER * f(k))
        {
            keep.push(d);
        }
    }
    keep.iter()
        .map(|d| Cam::new(d.dir, Vec3::Z, Vec2::splat((f(d) / 2.0).to_radians().tan())))
        .collect()
}

/// Boxes (x0, y0, x1, y1 in input pixels) with score (objectness × plate probability) ≥ `min` of one crop's output
/// at input side `s`: 6 values an anchor, the grids of strides 8, 16, 32 in turn.
pub(crate) fn boxes(v: &[f32], s: usize, min: f32) -> Vec<([f32; 4], f32)> {
    let mut b = vec![];
    let mut a = 0;
    for st in [8, 16, 32] {
        let g = s / st;
        for k in 0..g * g {
            let r = &v[a * 6..][..6];
            a += 1;
            let score = r[4] * r[5];
            if score < min {
                continue;
            }
            let st = st as f32;
            let c = Vec2::new(r[0] + (k % g) as f32, r[1] + (k / g) as f32) * st;
            let h = Vec2::new(r[2].exp(), r[3].exp()) * st / 2.0;
            b.push(([c.x - h.x, c.y - h.y, c.x + h.x, c.y + h.y], score));
        }
    }
    b
}

/// The plate detector and its input, made on first use.
pub(crate) struct Nets {
    pub net: net::Model,
    pub pi: In,
    pub pc: Crops,
}

impl Ai {
    /// The plate detector, taken out of `self` while it runs (put back after).
    pub(crate) fn plate_nets(&mut self) -> Result<Box<Nets>, String> {
        if let Some(n) = self.pl.take() {
            return Ok(n);
        }
        let s = PS as usize;
        Ok(Box::new(Nets {
            net: net::Model::from_embedded(&self.dev),
            pi: In::new(&self.dev, [MAX, 3, s, s])?,
            pc: Crops::new(&self.wd, &self.g[1], MAX, MAX * 3 * s * s),
        }))
    }

    /// Plates with score ≥ `min` on `crops` (`plate_crops`; square) and on the `ring`'s crops, `MAX` crops per run: per
    /// crop non-maximum suppression (IoU 0.45, YOLOX's own), then across crops as `faces`, the vehicle crops' first: a
    /// ring box only adds a spot no vehicle crop found. Returned apart, the vehicle crops' and the ring's own (for
    /// `Hide::ring`). Merged together, a ring box took a vehicle crop's place on the same plate (a higher score, or the
    /// vehicle box touching its crop's edge) and with its other width or score left the plate's track short of `Hide`'s
    /// rule: 2026-04-16 `_743` frame 0 (its second sure detection 27 px instead of 35), walk clip 604 frame 8401 (17 px,
    /// 0.83 to 0.87 replaced by 0.78 to 0.81).
    pub fn plates_on(
        &mut self,
        p: &Pano,
        crops: &[Cam],
        ring: &[Cam],
        min: f32,
    ) -> Result<[Vec<Region>; 2], String> {
        let n = self.plate_nets()?;
        let s = PS as usize;
        let a = (s / 8).pow(2) + (s / 16).pow(2) + (s / 32).pow(2);
        let mut all = [vec![], vec![]];
        for (c, ch) in [crops, ring].concat().chunks(MAX).enumerate() {
            let jobs: Vec<Job> = ch
                .iter()
                .enumerate()
                .map(|(i, c)| Job::new(c, [PS; 2], i * 3 * s * s, &NORM, p.w))
                .collect();
            let d = self.crop(&n.pc, p, &jobs, &n.pi);
            self.spent(0, d);
            let t = Instant::now();
            let v = read(n.net.forward(n.pi.t.clone().narrow(0, 0, ch.len())));
            for (i, cam) in ch.iter().enumerate() {
                all[(c * MAX + i >= crops.len()) as usize].extend(
                    nms(boxes(&v[i * 6 * a..][..6 * a], s, min), 0.45)
                        .into_iter()
                        .map(|(b, score)| place(cam, b, s as f32, score)),
                );
            }
            self.spent(2, t.elapsed());
        }
        self.pl = Some(n);
        let [v, mut r] = all.map(merge);
        r.retain(|d| d.size.x <= RW && v.iter().all(|k| iou(k.on(), d.on(), true) <= 0.5));
        Ok([v, r])
    }

    /// Plates with score ≥ `min` on the vehicles (YOLOX score ≥ `VMIN`) over `sphere()`, and those only `ring` adds
    /// (`plates_on`).
    pub fn plates(&mut self, p: &Pano, min: f32, ring: &[Cam]) -> Result<[Vec<Region>; 2], String> {
        let v = self.detect(p, &sphere(), VMIN);
        self.plates_on(p, &plate_crops(&v), ring, min)
    }

    /// The plates to hide on a frame by itself (a photo): the `sure` ones. A clip's go through `Hide::plates`, where
    /// weaker ones carry a track on.
    pub fn plates_still(&mut self, p: &Pano) -> Result<Vec<Region>, String> {
        let [mut r, _] = self.plates(p, SURE, &[])?;
        r.retain(|d| sure(d, p.w));
        Ok(r)
    }

    /// The crops `plates` searches on `p` with `ring` (last) as the detector sees them (`PS`² pixels, BGR, row-major),
    /// each with its boxes of score ≥ `min` in crop pixels after per-crop suppression. Tooling: training crops from the
    /// footage.
    pub fn plate_inputs(
        &mut self,
        p: &Pano,
        min: f32,
        ring: &[Cam],
    ) -> Result<Vec<(Cam, Vec<u8>, Vec<([f32; 4], f32)>)>, String> {
        let mut crops = plate_crops(&self.detect(p, &sphere(), VMIN));
        crops.extend_from_slice(ring);
        let n = self.plate_nets()?;
        let s = PS as usize;
        let a = (s / 8).pow(2) + (s / 16).pow(2) + (s / 32).pow(2);
        let mut out = vec![];
        for ch in crops.chunks(MAX) {
            let jobs: Vec<Job> = (ch.iter().enumerate())
                .map(|(i, c)| Job::new(c, [PS; 2], i * 3 * s * s, &NORM, p.w))
                .collect();
            let _ = self.crop(&n.pc, p, &jobs, &n.pi);
            let x = n.pi.t.clone().narrow(0, 0, ch.len());
            let (px, v) = (read(x.clone()), read(n.net.forward(x)));
            for (i, cam) in ch.iter().enumerate() {
                let im = &px[i * 3 * s * s..][..3 * s * s];
                let bgr = (0..s * s).flat_map(|k| {
                    (0..3).map(move |c| im[c * s * s + k].round().clamp(0.0, 255.0) as u8)
                });
                out.push((
                    *cam,
                    bgr.collect(),
                    nms(boxes(&v[i * 6 * a..][..6 * a], s, min), 0.45),
                ));
            }
        }
        self.pl = Some(n);
        Ok(out)
    }
}

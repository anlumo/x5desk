//! Wind filter for clip audio, plain DSP (no model). Wind on a microphone is loud, sudden and low: its spectrum falls
//! steeply with frequency and its level jumps within a second, where an engine holds a steady tone and a voice sits
//! mostly in 300–3400 Hz. So a fixed low cut where the rumble sits ([`FC`]), and while a gust is on, the bands below
//! [`TOP`] taken back down to their level between gusts. 48 kHz in 10 ms frames, as `crate::denoise` (which runs after
//! it); both sides with one set of gains (the X5's recordings are dual mono); [`DELAY`] samples late. The filter
//! subtracts what it removes from the input rather than resynthesising it, so strength 0 gives the input back bit for
//! bit and what it leaves alone (above [`TOP`] and the low cut) passes untouched. Measured: TODO.md "Wind filter".

use crate::fft::{C, Fft};

pub const FRAME: usize = 480;
/// 40 ms windows every 10 ms: 25 Hz bins, fine enough to place a low cut and bands under 300 Hz, while a gust's onset
/// still shows within a frame or two.
const N: usize = 4 * FRAME;
/// Output sample n is input sample n − DELAY: the window's span less one frame.
pub const DELAY: usize = N - FRAME;
/// Low cut corner, Hz: a 4th-order Butterworth magnitude (−24 dB per octave below). On the X5's rides the rumble
/// peaks at 25 Hz and is 4 dB down at 50 Hz, 9–11 dB at 75 Hz, 14–18 dB at 100 Hz (the wind stretches of 2026-04-13
/// and 04-29, 25 Hz bins), and a man's voice starts at ~85 Hz: 100 Hz loses 0.6 dB, 120 Hz 0.1 dB.
pub const FC: f32 = 80.0;
/// Gusts are taken down below this, Hz. Above it the rides' wind stretches are no louder than the engine stretches
/// (500–1000 Hz: −38 and −40 dB against −29 and −29, 2026-03-11 to 04-29), so a gust no longer stands out from the
/// sounds that stay; 300 or 1000 Hz changed the synthetic scores by tenths of a dB.
pub const TOP: f32 = 600.0;
/// A band's floor, its level between gusts, is its lowest smoothed level over the last HOLD × [`BLOCK`] frames (2 s):
/// gusts last 0.3–2 s, and whatever lasts longer (a steady wind, an engine starting, a new scene) is the floor from
/// then on.
const HOLD: usize = 8;
/// Frames per block of the floor's running minimum.
const BLOCK: usize = 25;
/// A band within this of its floor, dB, is left alone, and a gust is taken down to it: the smoothed levels of steady
/// sound wander that much (steady brown noise between the tests' gusts loses 0.5 dB at 100–300 Hz).
const KNEE: f32 = 3.0;
/// Smoothing of the band energies, s. One 25 Hz bin's power from one window scatters as much as its mean (exponential);
/// 30 ms, three frames of windows overlapping by 75 %, steadies it and still follows a gust's onset.
const TAU: f32 = 0.03;
/// The floor follows the band energies smoothed over this, s: the lowest of a quickly smoothed level sits far under a
/// steady sound's mean (one bin's level scatters), and the knee then cuts into it. At [`TAU`] steady brown noise lost
/// 2.5 dB at 100–300 Hz between the tests' gusts; 0.2 and 0.4 s let more of the synthetic gusts through (0.8 and 1.6 dB
/// less taken off at 100–300 Hz).
const SLOW: f32 = 0.1;
/// The gust weight goes from 0 where the excess over the floor below 100 Hz (where wind is loudest and a voice has
/// nothing) matches the level in 300–3000 Hz (the voice band) to 1 this many dB above it: a gust must outweigh what
/// is there to hear, so speech, and a gust under it, are left alone.
const WIDTH: f32 = 6.0;
/// Band edges in 25 Hz bins, 25–800 Hz: one bin each up to 125 Hz, wider above. Bands below [`LOW`] detect gusts;
/// bands below [`TOP`] are taken down; the last one, above [`TOP`], stays as it is.
const EB: [usize; 13] = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32];
const NB: usize = EB.len() - 1;
/// Bins below 100 Hz.
const LOW: usize = 4;
/// The voice band in bins: 300–3000 Hz.
const MID: std::ops::Range<usize> = 12..120;
/// Bins the filter may change: up to the last band's end (800 Hz); the low cut is 1 in f32 from there on.
const K: usize = EB[NB];

pub struct Wind {
    /// 0 = the input (delayed), 1 = full; the gains' dB scale with it.
    pub strength: f32,
    /// The last frame's gust weight: 0 none, 1 a gust.
    pub gust: f32,
    fft: Fft,
    /// sine window for analysis and synthesis: its square sums to 2 over the 4 windows a sample is in
    win: [f32; N],
    /// the low cut per bin
    hp: [f32; K],
    /// the last N input samples per side
    x: [[f32; N]; 2],
    /// overlap-add of the removed part: left in the real part, right in the imaginary
    acc: Vec<C>,
    za: Vec<C>,
    zb: Vec<C>,
    /// smoothed band energies (quickly, slowly), the voice band's smoothed energy
    s: [f32; NB],
    sl: [f32; NB],
    mid: f32,
    /// per band: the lowest smoothed energy in each of the last HOLD blocks, and in the block going on
    lows: [[f32; NB]; HOLD],
    low: [f32; NB],
    /// frames done
    n: usize,
}

impl Default for Wind {
    fn default() -> Wind {
        Wind::new()
    }
}

impl Wind {
    pub fn new() -> Wind {
        Wind {
            strength: 1.0,
            gust: 0.0,
            fft: Fft::new(N),
            win: std::array::from_fn(|i| {
                (std::f64::consts::PI * (i as f64 + 0.5) / N as f64).sin() as f32
            }),
            hp: std::array::from_fn(|k| {
                let f = k as f64 * 48000.0 / N as f64;
                (1.0 / (1.0 + (FC as f64 / f).powi(8)).sqrt()) as f32
            }),
            x: [[0.0; N]; 2],
            acc: vec![C::default(); N],
            za: vec![C::default(); N],
            zb: vec![C::default(); N],
            s: [0.0; NB],
            sl: [0.0; NB],
            mid: 0.0,
            lows: [[f32::MAX; NB]; HOLD],
            low: [f32::MAX; NB],
            n: 0,
        }
    }

    /// Filters one 10 ms frame of each side in place (48 kHz, ±1 full scale); the output is [`DELAY`] samples late.
    pub fn frame(&mut self, l: &mut [f32], r: &mut [f32]) {
        let (l, r) = (&mut l[..FRAME], &mut r[..FRAME]);
        for (x, v) in self.x.iter_mut().zip([&*l, &*r]) {
            x.copy_within(FRAME.., 0);
            x[N - FRAME..].copy_from_slice(v);
        }
        // both sides in one transform: left real, right imaginary
        for (i, z) in self.za.iter_mut().enumerate() {
            *z = C::new(self.x[0][i] * self.win[i], self.x[1][i] * self.win[i]);
        }
        self.fft.fwd(&self.za, &mut self.zb);
        let z = &self.zb;
        // the sides' mean per bin: left (a + b*) / 2, right (a − b*) / 2i with a = z[k], b = z[N − k]
        let p = |k: usize| {
            let (a, b) = (z[k], z[N - k]);
            let (mr, mi) = (a.r + b.r + a.i + b.i, a.i - b.i - a.r + b.r);
            0.0625 * (mr * mr + mi * mi)
        };
        // the first windows hold the zeros before the input: smoothing and floors start at the first full one
        let a = |t: f32| {
            if self.n < 4 {
                1.0
            } else {
                1.0 - (-(FRAME as f32) / (t * 48000.0)).exp()
            }
        };
        let (sm, ss) = (a(TAU), a(SLOW));
        let knee = 10f32.powf(KNEE / 10.0);
        let (mut lo, mut f) = (0f32, [f32::MAX; NB]);
        for b in 0..NB {
            let e: f32 = (EB[b]..EB[b + 1]).map(p).sum();
            self.s[b] += sm * (e - self.s[b]);
            self.sl[b] += ss * (e - self.sl[b]);
            if self.n >= 3 {
                self.low[b] = self.low[b].min(self.sl[b]);
                // never under 16-bit quantisation noise (a bin's share of it): after digital silence every sound
                // would be a gust
                let q = 2e-14 * (EB[b + 1] - EB[b]) as f32;
                f[b] = self
                    .lows
                    .iter()
                    .fold(self.low[b], |m, l| m.min(l[b]))
                    .max(q);
            }
            if EB[b + 1] <= LOW {
                lo += (self.s[b] - knee * f[b]).max(0.0);
            }
        }
        if self.n >= 3 && (self.n - 3) % BLOCK == BLOCK - 1 {
            self.lows.copy_within(1.., 0);
            self.lows[HOLD - 1] = self.low;
            self.low = [f32::MAX; NB];
        }
        self.n += 1;
        let e: f32 = MID.map(p).sum();
        self.mid += sm * (e - self.mid);
        self.gust = if lo > 0.0 {
            let q = 2e-14 * MID.len() as f32;
            (10.0 * (lo / self.mid.max(q)).log10() / WIDTH).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let s = self.strength;
        if s > 0.0 {
            // band gains (amplitude): down to the floor plus the knee, as far as the gust weight says
            let gb: [f32; NB] = std::array::from_fn(|b| {
                if EB[b] as f32 * 48000.0 / N as f32 >= TOP || self.s[b] <= 0.0 {
                    1.0
                } else {
                    (knee * f[b] / self.s[b]).min(1.0).powf(0.5 * self.gust)
                }
            });
            // per bin: linear between the band centres; the removed part is (1 − gain) of the spectrum, both halves
            // (the gain is real and even, so it filters both sides)
            let c = |b: usize| 0.5 * (EB[b] + EB[b + 1] - 1) as f32;
            self.za.fill(C::default());
            let mut b = 0;
            for k in 0..K {
                while b + 1 < NB && c(b + 1) <= k as f32 {
                    b += 1;
                }
                let g = if b + 1 < NB && k as f32 > c(b) {
                    let t = (k as f32 - c(b)) / (c(b + 1) - c(b));
                    gb[b] + t * (gb[b + 1] - gb[b])
                } else {
                    gb[b]
                };
                let m = 1.0 - (self.hp[k] * g).powf(s);
                let (a, n) = (self.zb[k], self.zb[(N - k) % N]);
                self.za[k] = C::new(a.r * m, a.i * m);
                if k > 0 {
                    self.za[N - k] = C::new(n.r * m, n.i * m);
                }
            }
            self.fft.fwd(&self.za, &mut self.zb);
            // inverse by index reversal; 0.5 undoes the windows' overlap
            let sc = 0.5 * N as f32;
            for i in 0..N {
                let (v, w) = (self.zb[(N - i) % N], self.win[i] * sc);
                self.acc[i].r += v.r * w;
                self.acc[i].i += v.i * w;
            }
        }
        for i in 0..FRAME {
            l[i] = self.x[0][i] - self.acc[i].r;
            r[i] = self.x[1][i] - self.acc[i].i;
        }
        self.acc.copy_within(FRAME.., 0);
        self.acc[N - FRAME..].fill(C::default());
    }
}

#[cfg(test)]
mod tests;

//! `X5_SPEECH=<file>`: a clean speech recording, which `keeps` also runs (the denoiser tests' `speech`).

use super::*;
use crate::denoise::tests::{speech, wind};
use std::f64::consts::PI;

/// One `Wind` at strength `s` over both sides, whole frames; the output with the delay dropped (the end flushed with
/// zeros), so it lines up with the input; the gust weight per frame.
fn run(l: &[f32], r: &[f32], s: f32) -> [Vec<f32>; 3] {
    let mut w = Wind::new();
    w.strength = s;
    let n = l.len();
    let m = (n + DELAY).div_ceil(FRAME) * FRAME;
    let (mut a, mut b, mut g) = (l.to_vec(), r.to_vec(), vec![]);
    a.resize(m, 0.0);
    b.resize(m, 0.0);
    for (x, y) in (a.as_chunks_mut::<FRAME>().0.iter_mut()).zip(b.as_chunks_mut::<FRAME>().0) {
        w.frame(x, y);
        g.push(w.gust);
    }
    [
        a[DELAY..DELAY + n].to_vec(),
        b[DELAY..DELAY + n].to_vec(),
        g,
    ]
}

fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f64 / (1u32 << 24) as f64 - 0.5) as f32
        })
        .collect()
}

/// Brown noise, high-passed at ~20 Hz: the denoiser tests' wind without its level wobble.
fn brown(n: usize, seed: u32) -> Vec<f32> {
    let (mut b, mut hp) = (0f64, 0f64);
    noise(n, seed)
        .iter()
        .map(|&v| {
            b = 0.998 * b + v as f64 * 0.1;
            hp += (b - hp) * 0.0026;
            (b - hp) as f32
        })
        .collect()
}

/// A voice: gliding harmonics (150 ± 30 Hz) in syllables with pauses, as the denoiser tests' synthetic voice but
/// pitched above the low cut.
fn voice(n: usize) -> Vec<f32> {
    let mut ph = 0f64;
    (0..n)
        .map(|i| {
            let t = i as f64 / 48000.0;
            // the phase integrates the glide (sin(2π f(t) t) would swing the pitch far wider)
            ph += 2.0 * PI * (150.0 + 30.0 * (2.0 * PI * 0.4 * t).sin()) / 48000.0;
            let gate = ((2.0 * PI * 2.5 * t).sin().max(0.0)
                * if (t % 3.0) < 2.2 { 1.0 } else { 0.0 })
            .powi(2);
            let v: f64 = (1..30)
                .map(|h| (ph * h as f64).sin() / (h as f64).powf(1.2))
                .sum();
            (v * gate * 0.08) as f32
        })
        .collect()
}

fn sine(n: usize, f: f64, a: f64) -> Vec<f32> {
    (0..n)
        .map(|i| (a * (2.0 * PI * f * i as f64 / 48000.0).sin()) as f32)
        .collect()
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Energy of `x[from..]` in each band (Hz, [lo, hi)): Hann windows of 4800 every 2400 (10 Hz bins).
fn bands(x: &[f32], from: usize, b: &[(f64, f64)]) -> Vec<f64> {
    let n = 4800;
    let fft = Fft::new(n);
    let (mut za, mut zb) = (vec![C::default(); n], vec![C::default(); n]);
    let mut e = vec![0f64; b.len()];
    for at in (from..x.len() - n).step_by(n / 2) {
        for (i, z) in za.iter_mut().enumerate() {
            let w = 0.5 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / n as f64).cos();
            *z = C::new(x[at + i] * w as f32, 0.0);
        }
        fft.fwd(&za, &mut zb);
        for (e, &(lo, hi)) in e.iter_mut().zip(b) {
            *e += (lo as usize / 10..hi as usize / 10)
                .map(|k| (zb[k].r as f64).powi(2) + (zb[k].i as f64).powi(2))
                .sum::<f64>();
        }
    }
    e
}

/// SNR (dB) of `y` against `x` from sample `from`.
fn snr(x: &[f32], y: &[f32], from: usize) -> f64 {
    let (mut s, mut e) = (0f64, 0f64);
    for (a, b) in x[from..].iter().zip(&y[from..]) {
        (s, e) = (s + (*a as f64).powi(2), e + (*b as f64 - *a as f64).powi(2));
    }
    10.0 * (s / e.max(1e-30)).log10()
}

/// Strength 0 gives each side back DELAY samples late, bit for bit.
#[test]
fn passthrough() {
    let n = 48000;
    let (l, r) = (noise(n, 3), wind(n, 5));
    let [a, b, _] = run(&l, &r, 0.0);
    assert!(a == l && b == r);
}

/// Frame by frame equals the filter applied to the whole input at once: windows of N every FRAME, each spectrum times
/// the gain (here the low cut alone, no gust), overlap-added, subtracted from the input; the two sides different (one
/// transform carries both).
#[test]
fn streams() {
    let n = 2 * 48000;
    // steady: no gust
    let hiss: Vec<f32> = noise(n, 1).iter().map(|v| v * 0.01).collect();
    let l = add(&add(&sine(n, 60.0, 0.1), &sine(n, 440.0, 0.1)), &hiss);
    let r = add(&sine(n, 110.0, 0.2), &sine(n, 35.0, 0.05));
    let [a, b, g] = run(&l, &r, 1.0);
    assert!(g.iter().all(|&g| g == 0.0), "a gust in steady tones");
    let w = Wind::new();
    let (fft, mut za, mut zb) = (Fft::new(N), vec![C::default(); N], vec![C::default(); N]);
    let mut acc = vec![[0f64; 2]; n + N];
    // window j covers input samples (j + 1) · FRAME − N .. (j + 1) · FRAME
    for j in 0..(n + DELAY).div_ceil(FRAME) {
        let at = (j + 1) as isize * FRAME as isize - N as isize;
        for (i, z) in za.iter_mut().enumerate() {
            let t = at + i as isize;
            let v = |x: &[f32]| x.get(t as usize).filter(|_| t >= 0).copied().unwrap_or(0.0);
            *z = C::new(v(&l) * w.win[i], v(&r) * w.win[i]);
        }
        fft.fwd(&za, &mut zb);
        for (k, z) in zb.iter_mut().enumerate() {
            let k = k.min(N - k);
            let m = if k < K { 1.0 - w.hp[k] } else { 0.0 };
            *z = C::new(z.r * m, z.i * m);
        }
        fft.fwd(&zb, &mut za);
        for i in 0..N {
            let t = at + i as isize;
            if (0..n as isize).contains(&t) {
                let v = za[(N - i) % N];
                let s = (0.5 * N as f32 * w.win[i]) as f64;
                acc[t as usize][0] += v.r as f64 * s;
                acc[t as usize][1] += v.i as f64 * s;
            }
        }
    }
    let d = |y: &[f32], x: &[f32], c: usize| {
        (0..n)
            .map(|i| (y[i] as f64 - (x[i] as f64 - acc[i][c])).abs())
            .fold(0f64, f64::max)
    };
    let (dl, dr) = (d(&a, &l, 0), d(&b, &r, 1));
    println!("streamed against whole: max difference left {dl:.2e}, right {dr:.2e}");
    assert!(dl < 1e-6 && dr < 1e-6, "{dl} {dr}");
    // the low cut on the right: 35 Hz down by its gain there, 110 Hz nearly kept
    let e = |x: &[f32]| bands(x, 9600, &[(20.0, 50.0), (100.0, 120.0)]);
    let (i, o) = (e(&r), e(&b));
    let db = |k: usize| 10.0 * (o[k] / i[k]).log10();
    println!("low cut: 35 Hz {:.1} dB, 110 Hz {:.2} dB", db(0), db(1));
    assert!(db(0) < -20.0 && db(1) > -0.6);
}

/// What stays: a steady tone, an engine-like harmonic drone, a voice (and recorded speech with `X5_SPEECH`) through the
/// filter alone, against the input: no gust found, and above 100 Hz nearly untouched.
#[test]
fn keeps() {
    let n = 6 * 48000;
    let tone = add(&sine(n, 1000.0, 0.1), &sine(n, 250.0, 0.05));
    // harmonics of 120 Hz under a slow wobble, and a little hiss
    let drone: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / 48000.0;
            let v: f64 = (1..12)
                .map(|h| (2.0 * PI * 120.0 * h as f64 * t).sin() / h as f64)
                .sum();
            (0.05 * v * (1.0 + 0.2 * (2.0 * PI * 0.7 * t).sin())) as f32
        })
        .collect();
    let drone = add(
        &drone,
        &noise(n, 9).iter().map(|v| v * 0.002).collect::<Vec<_>>(),
    );
    let mut all = vec![("tone", tone), ("engine drone", drone), ("voice", voice(n))];
    if std::env::var_os("X5_SPEECH").is_some() {
        all.push(("recorded speech", speech(n as f64 / 48000.0).0));
    }
    for (name, x) in all {
        let [y, _, g] = run(&x, &x, 1.0);
        let b = [(100.0, 300.0), (300.0, 1000.0), (1000.0, 8000.0)];
        let (i, o) = (bands(&x, 9600, &b), bands(&y, 9600, &b));
        let db: Vec<f64> = i
            .iter()
            .zip(&o)
            .map(|(i, o)| 10.0 * (o / i).log10())
            .collect();
        let gmax = g[4..].iter().fold(0f32, |m, &g| m.max(g));
        println!(
            "{name}: gust weight at most {gmax:.2}; 100-300 Hz {:+.2} dB, 300-1000 {:+.2}, 1000-8000 {:+.2}; SNR \
             against the input {:.1} dB",
            db[0],
            db[1],
            db[2],
            snr(&x, &y, 9600)
        );
        assert!(gmax < 0.1, "{name}: a gust");
        assert!(db.iter().all(|d| d.abs() < 0.5), "{name}: {db:?}");
    }
}

/// Gusts: brown noise under bursts 15 dB up, 0.6 s every 2.5 s. During the bursts the band below 100 Hz comes down by
/// over 20 dB (low cut and gust), 100–300 Hz by over 10 dB, 300–1000 Hz by over 3 dB (measured 23.6, 12.4, 5.2 dB);
/// between them 100–300 Hz loses under 1 dB (0.5).
#[test]
fn gusts() {
    let n = 15 * 48000;
    let b = brown(n, 13);
    let lvl = 10f64.powf(15.0 / 20.0) - 1.0;
    let env = |i: usize| {
        let t = (i as f64 / 48000.0) % 2.5;
        if (1.0..1.6).contains(&t) {
            1.0 + lvl * (PI * (t - 1.0) / 0.6).sin().powi(2)
        } else {
            1.0
        }
    };
    let x: Vec<f32> = b
        .iter()
        .enumerate()
        .map(|(i, v)| (*v as f64 * env(i) * 0.05) as f32)
        .collect();
    let [y, _, g] = run(&x, &x, 1.0);
    // bursts: the middle 0.4 s of each after the first (the floor needs 2 s); lulls: 0.2–0.8 s
    let pick = |a: f64, z: f64| -> Vec<std::ops::Range<usize>> {
        (1..6)
            .map(|k| {
                let o = 2.5 * k as f64;
                ((o + a) * 48000.0) as usize..((o + z) * 48000.0) as usize
            })
            .collect()
    };
    let band = |x: &[f32], rs: &[std::ops::Range<usize>], lo: f64, hi: f64| -> f64 {
        rs.iter()
            .map(|r| bands(&x[r.start - 4800..r.end + 4800], 4800, &[(lo, hi)])[0])
            .sum()
    };
    let (gu, lu) = (pick(1.1, 1.5), pick(0.2, 0.8));
    let db = |rs: &[std::ops::Range<usize>], lo, hi| {
        10.0 * (band(&x, rs, lo, hi) / band(&y, rs, lo, hi)).log10()
    };
    let (g0, g1, g2, l1) = (
        db(&gu, 20.0, 100.0),
        db(&gu, 100.0, 300.0),
        db(&gu, 300.0, 1000.0),
        db(&lu, 100.0, 300.0),
    );
    // frame j's window ends at sample (j + 1) · FRAME
    let w: Vec<f32> = gu
        .iter()
        .flat_map(|r| g[r.start / FRAME + 1..r.end / FRAME + 2].to_vec())
        .collect();
    let on = w.iter().sum::<f32>() / w.len() as f32;
    println!(
        "gusts 15 dB up: taken down {g0:.1} dB below 100 Hz, {g1:.1} dB at 100-300 Hz, {g2:.1} dB at 300-1000 Hz \
         (gust weight there {on:.2} on average); between them 100-300 Hz {l1:.1} dB"
    );
    assert!(on > 0.9 && g0 > 20.0 && g1 > 10.0 && g2 > 3.0 && l1.abs() < 1.0);
}

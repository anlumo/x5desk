//! Loudness from the AAC track: on the two channels it is heard on, and none from a track the decoder refuses. The
//! tracks are the workspace encoder's (`X5_FIXTURES`, default: the system temp dir).

use super::*;
use media::{audio::Aac, mp4::Mp4};
use std::{f32::consts::TAU, path::PathBuf};

fn fixtures() -> PathBuf {
    std::env::var_os("X5_FIXTURES").map_or_else(std::env::temp_dir, PathBuf::from)
}

/// An M4A at `p` from the workspace's AAC encoder and muxer (pts from 0), 48 kHz AAC-LC, 2 s: `f` Hz on each of one
/// or two channels, rising from 0.05 to 0.45 (the second at half that); four tones: the X5's 360° audio ASC (channel
/// configuration 4) over packets that are no audio, which every consumer refuses from the ASC. Its ASC.
fn m4a(p: &Path, f: &[f32]) -> Vec<u8> {
    use media::{aacenc::Enc, mp4::Codec, mux::Mux};
    let ch = f.len();
    let (asc, aus) = if ch > 2 {
        (vec![0x11, 0xa0], vec![vec![0x5a; 16]; 94])
    } else {
        let n = 96000;
        let pcm: Vec<f32> = (0..n * ch)
            .map(|i| {
                let (k, c) = (i / ch, i % ch);
                (TAU * f[c] * k as f32 / 48000.0).sin() * (0.05 + 0.4 * k as f32 / n as f32)
                    / (1 + c) as f32
            })
            .collect();
        let mut e = Enc::new(48000, ch as u16, 64000 * ch as u32).unwrap();
        let mut aus = vec![];
        e.push(&pcm, |a, _, _| aus.push(a.to_vec()));
        e.finish(|a, _, _| aus.push(a.to_vec()));
        (e.asc().to_vec(), aus)
    };
    let mut x = Mux::create(p).unwrap();
    let codec = Codec::Aac {
        asc: asc.clone(),
        rate: 48000,
        ch: ch as u16,
    };
    let t = x.track(codec, 48000, 0, 0, false).unwrap();
    for (k, a) in aus.iter().enumerate() {
        let k = k as i64 * 1024;
        x.write(t, a, k, k, 1024, true).unwrap();
    }
    x.finish(false).unwrap();
    asc
}

/// Loudness is the mean square of the two channels a track is heard on (`Aac::stereo`): a mono track's is its one
/// channel's, a stereo one's both channels', per bin bit-exact with the mean over the decoder's planes (the sum and
/// count each bin keeps, as before the tracks were heard on two).
#[test]
fn loudness_on_two() {
    for f in [&[300.0][..], &[500.0, 700.0]] {
        let p = fixtures().join(format!(
            "x5desk-loud-{}-{}.m4a",
            f.len(),
            std::process::id()
        ));
        let asc = m4a(&p, f);
        let mut sc = Scorer::new(2.0);
        sc.audio(&p).unwrap();
        // the planes, `c` a frame: their mean square per 0.1 s
        let (m, mut a) = (Mp4::open(&p).unwrap(), Aac::any(&asc).unwrap());
        std::fs::remove_file(&p).unwrap();
        let (mut want, c, mut b) = (Scorer::new(2.0), f.len(), vec![]);
        let (mut e, mut n, mut w) = (0.0f64, 0, 0);
        for s in &m.tracks[0].samples {
            m.read(s, &mut b).unwrap();
            for x in a.decode(&b).unwrap().chunks_exact(c) {
                e += x.iter().map(|v| (v * v) as f64).sum::<f64>() / c as f64;
                n += 1;
                if n == 4800 {
                    let db = 10.0 * (e / n as f64).max(1e-10).log10();
                    want.push(Sig::Audio, (w as f64 + 0.5) / 10.0, db as f32);
                    (e, n, w) = (0.0, 0, w + 1);
                }
            }
        }
        let bins = |s: &Scorer| {
            s.acc
                .iter()
                .map(|x| (x[3].0.to_bits(), x[3].1))
                .collect::<Vec<_>>()
        };
        let db: Vec<f32> = sc.acc.iter().map(|x| x[3].0 / x[3].1 as f32).collect();
        println!("{} channel(s): {w} windows, per bin {db:.1?} dB", f.len());
        assert_eq!(Sig::Audio as usize, 3);
        assert_eq!(bins(&sc), bins(&want), "{} channel(s)", f.len());
        assert!(w == 20 && db[0] < db[3] - 6.0, "{} channel(s)", f.len());
    }
}

/// A track the decoder refuses (four channels) scores no loudness: `audio` goes on (Ok), with one line on stderr that
/// names the file and the reason (seen in a child process of this test), and the clip's other signals count as before:
/// its highlights are those of the same signals without audio.
#[test]
fn quad_left_out() {
    if let Some(p) = std::env::var_os("X5_TRACK_QUAD") {
        Scorer::new(2.0).audio(Path::new(&p)).unwrap();
        return;
    }
    let p = fixtures().join(format!("x5desk-quad-{}.m4a", std::process::id()));
    let asc = m4a(&p, &[1.0; 4]);
    let moving = || {
        let mut s = Scorer::new(20.0);
        for i in 0..200 {
            let t = i as f64 / 10.0;
            s.push(
                Sig::Motion,
                t,
                if (4.0..6.0).contains(&t) { 1.5 } else { 0.05 },
            );
        }
        s
    };
    let mut sc = moving();
    sc.audio(&p).unwrap();
    let o = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["high::tests::quad_left_out", "--exact", "--nocapture"])
        .env("X5_TRACK_QUAD", &p)
        .output()
        .unwrap();
    std::fs::remove_file(&p).unwrap();
    let err = String::from_utf8_lossy(&o.stderr);
    let line = format!(
        "{}: loudness left out: {}",
        p.display(),
        Aac::new(&asc).err().unwrap()
    );
    println!("the child's stderr: {err:?}");
    assert!(o.status.success(), "{err}");
    assert_eq!(err.lines().filter(|l| *l == line).count(), 1, "{err}");
    assert!(sc.acc.iter().all(|x| x[3] == (0.0, 0)));
    assert_eq!(sc.pick(4.0), moving().pick(4.0));
}

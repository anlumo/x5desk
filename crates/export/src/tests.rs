//! A timeline clip's audio in the mixdown (`Voice`) from tracks of the workspace's AAC encoder (`X5_FIXTURES`,
//! default: the system temp dir), without lenses: only its AAC track is read.

use super::*;
use std::f32::consts::TAU;

fn fixtures() -> PathBuf {
    std::env::var_os("X5_FIXTURES").map_or_else(std::env::temp_dir, PathBuf::from)
}

/// An M4A at `p` from the workspace's AAC encoder and muxer (pts from 0), 48 kHz AAC-LC, 2 s: `f` Hz on each of one
/// or two channels, rising from 0.05 to 0.45 (the second at half that); four tones: the X5's 360° audio ASC (channel
/// configuration 4) over packets that are no audio, which every consumer refuses from the ASC. Its ASC.
fn m4a(p: &Path, f: &[f32]) -> Vec<u8> {
    use media::mux::Mux;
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
        let mut e = aacenc::Enc::new(48000, ch as u16, 64000 * ch as u32).unwrap();
        let mut aus = vec![];
        e.push(&pcm, |a, _, _| aus.push(a.to_vec()));
        e.finish(|a, _, _| aus.push(a.to_vec()));
        (e.asc().to_vec(), aus)
    };
    let mut x = Mux::create(p).unwrap();
    let codec = mp4::Codec::Aac {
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

/// A timeline of `p` from 0.5 to 1.5 s at 1×, and a plan whose one clip is `p` opened: its AAC track, no lenses.
fn plan(p: &Path) -> (edit::Timeline, Plan) {
    let mut tl = edit::Timeline::new(edit::Rate {
        num: 30000,
        den: 1001,
    });
    tl.files.push(edit::File {
        path: p.to_string_lossy().into(),
        dur: 2.0,
    });
    tl.clips.push(edit::Clip::new(0, 0.5, 1.5));
    tl.fix();
    tl.check().unwrap();
    let c = Clip {
        mp4: vec![Mp4::open(p).unwrap()],
        lens: [(0, 0); 2],
        times: vec![],
        fps: synth::FPS,
        meta: insv::Meta::default(),
        cal: Calib::parse(synth::CAL).unwrap(),
        aac: Some((0, 0)),
        poses: None,
    };
    let p = Plan {
        clips: vec![c],
        runs: vec![],
        spans: vec![],
        fps: synth::FPS,
        of: vec![0],
    };
    (tl, p)
}

/// A clip's audio is heard on two channels (`Aac::stereo`), as before: a mono track on both sides (left and right
/// equal, bit for bit), a stereo one as it is. Through the stretch at 1× (no fades here: the mixer adds them) each
/// side follows its decoded channel (over 100 dB SNR; one side alone, a swap or a gain would not).
#[test]
fn voice_on_two() {
    for f in [&[300.0][..], &[500.0, 700.0]] {
        let c = f.len();
        let p = fixtures().join(format!("x5desk-voice-{c}-{}.m4a", std::process::id()));
        let asc = m4a(&p, f);
        let (tl, pl) = plan(&p);
        let mut v = Voice::new(&tl, &pl, 0, None, None).unwrap();
        v.fill(&tl, &pl, u64::MAX).unwrap();
        let (m, mut a, mut b, mut planes) = (
            Mp4::open(&p).unwrap(),
            Aac::any(&asc).unwrap(),
            vec![],
            vec![],
        );
        std::fs::remove_file(&p).unwrap();
        for s in &m.tracks[0].samples {
            m.read(s, &mut b).unwrap();
            planes.extend_from_slice(a.decode(&b).unwrap());
        }
        // output frame i plays source frame a0 + i; the stretch's first and last frames left out
        let (a0, y) = ((tl.content(0, 0.0) * R).round() as usize, &v.y);
        let n = y.len() / 2;
        let snr = |side: usize| {
            let (mut s, mut e) = (0f64, 0f64);
            for i in 1024..n - 1024 {
                let r = planes[(a0 + i) * c + side.min(c - 1)] as f64;
                (s, e) = (s + r * r, e + (y[2 * i + side] as f64 - r).powi(2));
            }
            10.0 * (s / e.max(1e-300)).log10()
        };
        let (l, r) = (snr(0), snr(1));
        let same = y.chunks_exact(2).all(|x| x[0].to_bits() == x[1].to_bits());
        println!("{c} channel(s): {n} frames, SNR {l:.1} / {r:.1} dB, left = right: {same}");
        // 30 frames at 29.97 fps
        assert_eq!(
            n as u64,
            (tl.out.fps.t(tl.frames(0).end) * R).round() as u64
        );
        assert_eq!(same, c == 1);
        assert!(l > 100.0 && r > 100.0, "{c} channel(s): {l} / {r} dB");
    }
}

/// A track the decoder refuses (four channels) fails its clip's voice as before it was heard on two, with
/// `Aac::new`'s text.
#[test]
fn voice_refuses_quad() {
    let p = fixtures().join(format!("x5desk-voice-4-{}.m4a", std::process::id()));
    let asc = m4a(&p, &[1.0; 4]);
    let (tl, pl) = plan(&p);
    std::fs::remove_file(&p).unwrap();
    let e = Voice::new(&tl, &pl, 0, None, None).err().unwrap();
    println!("four channels: {e}");
    assert_eq!(e, format!("clip 0: AAC: {}", Aac::new(&asc).err().unwrap()));
}

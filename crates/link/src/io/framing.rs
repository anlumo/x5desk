//! One per open session. Only this layer selects the sync, packet and sequence rules.
use crate::{Error, Link, Result, ucd2, wire};
use std::hash::{BuildHasher, RandomState};

pub(super) enum Framing {
    Legacy,
    Ucd2 { seq: u8 },
}

impl Framing {
    pub(super) fn new(link: &impl Link) -> Self {
        if link.ucd2() {
            Self::Ucd2 { seq: 0 }
        } else {
            Self::Legacy
        }
    }

    pub(super) fn initial_id(&self) -> u32 {
        match self {
            Self::Legacy => 0,
            // No sync marker to discard queued answers from the previous UCD2 session.
            Self::Ucd2 { .. } => RandomState::new().hash_one(()) as u32 & 0x3fff_ffff,
        }
    }

    pub(super) fn begin(&self, link: &mut impl Link) -> Result<()> {
        if let Self::Legacy = self {
            link.send(wire::SYNC)?;
        }
        Ok(())
    }

    /// Keep a possible split marker. Legacy consumes it, UCD2 needs it for the first packet.
    pub(super) fn align(&self, rx: &mut Vec<u8>) -> Result<bool> {
        let (start, keep) = match self {
            Self::Legacy => {
                if rx.windows(wire::BUSY.len()).any(|w| w == wire::BUSY) {
                    return Err(Error::Busy);
                }
                (wire::mark(rx), wire::MARK.len() - 1)
            }
            Self::Ucd2 { .. } => {
                const PREFIX: &[u8] = b"UCD2\x01\x0c";
                (
                    rx.windows(PREFIX.len()).position(|w| w == PREFIX),
                    PREFIX.len() - 1,
                )
            }
        };
        rx.drain(..start.unwrap_or_else(|| rx.len().saturating_sub(keep)));
        Ok(start.is_some())
    }

    pub(super) fn next<'a>(&self, bytes: &'a [u8]) -> Result<Option<(wire::Pkt<'a>, usize)>> {
        match self {
            Self::Legacy => wire::next(bytes),
            Self::Ucd2 { .. } => wire::next_ucd2(bytes),
        }
        .map_err(|_| Error::Desync)
    }

    fn envelope(seq: &mut u8, kind: u8, payload: &[u8]) -> Vec<u8> {
        *seq = ucd2::next_host_seq(*seq);
        ucd2::encode(kind, *seq, payload)
    }

    pub(super) fn heartbeat(&mut self, link: &mut impl Link) -> Result<()> {
        match self {
            Self::Legacy => link.send(wire::HB)?,
            Self::Ucd2 { seq } => link.send(&Self::envelope(seq, 5, &[]))?,
        }
        Ok(())
    }

    pub(super) fn request(
        &mut self,
        link: &mut impl Link,
        out: &mut Vec<u8>,
        code: u16,
        id: u32,
        body: &[u8],
    ) -> Result<()> {
        match self {
            Self::Legacy => {
                let n = body.len().div_ceil(wire::FRAG).max(1);
                for i in 0..n {
                    out.clear();
                    wire::msg(
                        out,
                        code,
                        id,
                        i + 1 == n,
                        &body[i * wire::FRAG..((i + 1) * wire::FRAG).min(body.len())],
                    );
                    link.send(out)?
                }
            }
            Self::Ucd2 { seq } => {
                out.clear();
                out.extend(wire::message_header(code, id, true));
                out.extend_from_slice(body);
                link.send(&Self::envelope(seq, 4, out))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_markers() {
        for (framing, marker, tail) in [
            (Framing::Legacy, wire::MARK, &[][..]),
            (
                Framing::Ucd2 { seq: 0 },
                &b"UCD2\x01\x0c"[..],
                &b"UCD2\x01\x0c"[..],
            ),
        ] {
            for split in 0..marker.len() {
                let mut rx = vec![0xab; 100];
                rx.extend(&marker[..split]);
                assert!(!framing.align(&mut rx).unwrap());
                assert!(rx.len() < marker.len());
                rx.extend(&marker[split..]);
                rx.push(42);
                assert!(framing.align(&mut rx).unwrap());
                assert_eq!(rx, [tail, &[42]].concat());
            }
        }
        assert!(matches!(
            Framing::Legacy.align(&mut wire::BUSY.to_vec()),
            Err(Error::Busy)
        ));
    }
}

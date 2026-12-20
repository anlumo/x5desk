//! X6 USB framing. The CRC consumes each byte as a zero-extended 32-bit word.
const TABLE: [u32; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut k = 0;
        while k < 8 {
            c = (c << 1) ^ if c >> 31 != 0 { 0x04c1_1db7 } else { 0 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

fn check(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..4 {
            crc = (crc << 8) ^ TABLE[(crc >> 24) as usize];
        }
    }
    crc
}

/// One outgoing counter per X6 USB session, shared by all packet types.
/// The X6 v1.4.165 stopped replying to status reads sent with counter 0.
/// Leave the codec unrestricted for received packets and generated test packets.
pub(super) fn next_host_seq(previous: u8) -> u8 {
    previous.wrapping_add(1).max(1)
}

pub(super) fn encode(kind: u8, seq: u8, payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(16 + payload.len());
    b.extend_from_slice(b"UCD2\x01\x0c");
    b.extend([kind, seq]);
    b.extend(
        u32::try_from(payload.len())
            .expect("UCD2 payload size")
            .to_le_bytes(),
    );
    b.extend_from_slice(payload);
    b.extend(check(&b).to_le_bytes());
    b
}

#[derive(Debug, PartialEq)]
pub(super) enum Packet<'a> {
    Heartbeat(u8),
    Message {
        seq: u8,
        code: u16,
        notification: bool,
        end: bool,
        id: u32,
        body: &'a [u8],
    },
    Other(u8),
}

/// A complete USB transfer holding one UCD2 packet.
pub(super) fn decode(b: &[u8]) -> Result<Packet<'_>, &'static str> {
    if b.len() < 16 || !b.starts_with(b"UCD2\x01\x0c") {
        return Err("unknown or incomplete UCD2 header");
    }
    let len = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
    if len != b.len() - 16 {
        return Err("UCD2 length mismatch");
    }
    if check(&b[..b.len() - 4]).to_le_bytes() != b[b.len() - 4..] {
        return Err("UCD2 check mismatch");
    }
    let p = &b[12..b.len() - 4];
    let seq = b[7];
    match b[6] {
        5 if p.is_empty() => Ok(Packet::Heartbeat(seq)),
        4 if p.len() < 9 => Err("short message"),
        // Raw trailer records (1) and protobuf replies (2) share the message header.
        4 if matches!(p[2], 1 | 2) => {
            // Same 9-byte message header as link::wire, inside a different envelope.
            let flags = u32::from_le_bytes(p[3..7].try_into().unwrap());
            Ok(Packet::Message {
                seq,
                code: u16::from_le_bytes([p[0], p[1]]),
                notification: flags & (1 << 30) != 0,
                end: flags & (1 << 31) != 0,
                id: flags & 0x3fff_ffff,
                body: &p[9..],
            })
        }
        kind => Ok(Packet::Other(kind)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_counter_skips_zero_on_every_rollover() {
        let mut seq = 0;
        for i in 0..1060 {
            seq = next_host_seq(seq);
            assert_eq!(usize::from(seq), i % 255 + 1);
        }
    }

    #[test]
    fn generated_notification() {
        let mut payload = crate::wire::message_header(8198, 123, true).to_vec();
        payload[6] |= 0x40;
        payload.extend([8, 7]);
        let frame = encode(4, 0, &payload);
        assert_eq!(
            decode(&frame),
            Ok(Packet::Message {
                seq: 0,
                code: 8198,
                notification: true,
                end: true,
                id: 123,
                body: &[8, 7],
            })
        );
        assert!(decode(&encode(4, 1, &[0; 8])).is_err());
        let mut damaged = frame;
        damaged[7] ^= 1;
        assert!(decode(&damaged).is_err());
    }

    #[test]
    fn generated_heartbeat_has_known_check() {
        let frame = encode(5, 1, &[]);
        // Independent bitwise calculation over the generated header.
        assert_eq!(&frame[12..], &0xb2342811u32.to_le_bytes());
        assert_eq!(decode(&frame), Ok(Packet::Heartbeat(1)));
        assert!(decode(&frame[..15]).is_err());
        let mut wrong_length = frame;
        wrong_length[8] = 1;
        assert_eq!(decode(&wrong_length), Err("UCD2 length mismatch"));
    }
}

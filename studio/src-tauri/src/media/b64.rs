// Minimal base64. A whole crate for two functions is not worth the dependency: the
// webview sends uploads as base64 and the OpenAI wire format wants data URLs.
//
// Decoding is strict about the alphabet and rejects a length that cannot be valid, so a
// corrupted upload surfaces as an error instead of silently truncated bytes.

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity((bytes.len() + 2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(triple >> 18) as usize & 0x3f] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 0x3f] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(triple >> 6) as usize & 0x3f] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[triple as usize & 0x3f] as char
        } else {
            '='
        });
    }
    out
}

fn value(byte: u8) -> Option<u32> {
    match byte {
        b'A'..=b'Z' => Some((byte - b'A') as u32),
        b'a'..=b'z' => Some((byte - b'a') as u32 + 26),
        b'0'..=b'9' => Some((byte - b'0') as u32 + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Accepts padding, ignores ASCII whitespace (a pasted data URL can be wrapped).
pub fn decode(text: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 3);
    let mut quad = [0u32; 4];
    let mut filled = 0usize;
    let mut pad = 0usize;
    let mut done = false;
    for byte in text.bytes() {
        match byte {
            b'\r' | b'\n' | b' ' | b'\t' => continue,
            b'=' => {
                if done || pad >= 2 {
                    return Err("invalid base64 padding".into());
                }
                quad[filled] = 0;
                filled += 1;
                pad += 1;
            }
            other => {
                if done || pad > 0 {
                    return Err("invalid base64: data after padding".into());
                }
                let Some(v) = value(other) else {
                    return Err("invalid base64 character".into());
                };
                quad[filled] = v;
                filled += 1;
            }
        }
        if filled == 4 {
            let triple = (quad[0] << 18) | (quad[1] << 12) | (quad[2] << 6) | quad[3];
            out.push((triple >> 16) as u8);
            if pad == 0 {
                out.push((triple >> 8) as u8);
                out.push(triple as u8);
            } else if pad == 1 {
                out.push((triple >> 8) as u8);
            }
            filled = 0;
            done = pad > 0;
            pad = 0;
        }
    }
    if filled != 0 {
        return Err("invalid base64 length".into());
    }
    Ok(out)
}

/// Strip a `data:<mime>;base64,` prefix if the caller pasted a whole data URL.
pub fn strip_data_url(text: &str) -> &str {
    match text.find(";base64,") {
        Some(index) if text.starts_with("data:") => &text[index + ";base64,".len()..],
        _ => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_every_remainder() {
        for length in 0..40usize {
            let bytes: Vec<u8> = (0..length).map(|i| (i * 37 % 251) as u8).collect();
            assert_eq!(decode(&encode(&bytes)).unwrap(), bytes, "length {length}");
        }
    }

    #[test]
    fn matches_rfc_vectors() {
        assert_eq!(encode(b"abc"), "YWJj");
        assert_eq!(encode(b"ab"), "YWI=");
        assert_eq!(encode(b"a"), "YQ==");
        assert_eq!(decode("YWJjZA==").unwrap(), b"abcd");
        assert_eq!(decode("YWJj\nZA==").unwrap(), b"abcd");
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode("!!!!").is_err());
        assert!(decode("YWJjZA=").is_err());
        assert!(decode("YQ==YQ==").is_err());
    }

    #[test]
    fn data_url_prefix_is_stripped() {
        assert_eq!(strip_data_url("data:image/png;base64,YWJj"), "YWJj");
        assert_eq!(strip_data_url("YWJj"), "YWJj");
    }
}

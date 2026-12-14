// A tiny scriptable HTTP mock for the media adapters, plus real image/video bytes.
//
// The adapters speak three protocols (OpenAI Images, ComfyUI, a generic async video API).
// One mock with a route closure covers all of them, records every request and can change
// its answer between polls, which is exactly what a `/history` loop needs.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[derive(Clone, Debug)]
pub struct Reply {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn json(value: Value) -> Self {
        Self {
            status: 200,
            content_type: "application/json".into(),
            body: value.to_string().into_bytes(),
        }
    }

    pub fn json_status(status: u16, value: Value) -> Self {
        Self { status, ..Self::json(value) }
    }

    pub fn bytes(content_type: &str, body: Vec<u8>) -> Self {
        Self { status: 200, content_type: content_type.into(), body }
    }
}

pub type Handler = Arc<dyn Fn(&str, &[u8]) -> Reply + Send + Sync>;

pub struct MediaMock {
    pub base_url: String,
    pub hits: Arc<Mutex<Vec<(String, Vec<u8>)>>>,
}

impl MediaMock {
    pub async fn start(handler: Handler) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind media mock");
        let addr = listener.local_addr().expect("mock addr");
        let hits: Arc<Mutex<Vec<(String, Vec<u8>)>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded = hits.clone();
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else { break };
                let handler = handler.clone();
                let recorded = recorded.clone();
                tokio::spawn(async move {
                    serve(socket, handler, recorded).await;
                });
            }
        });
        Self { base_url: format!("http://{addr}"), hits }
    }

    pub fn paths(&self) -> Vec<String> {
        self.hits.lock().unwrap().iter().map(|(path, _)| path.clone()).collect()
    }

    pub fn bodies(&self) -> Vec<Value> {
        self.hits
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(_, body)| serde_json::from_slice::<Value>(body).ok())
            .collect()
    }

    pub fn count(&self, needle: &str) -> usize {
        self.paths().iter().filter(|path| path.contains(needle)).count()
    }
}

async fn serve(mut socket: TcpStream, handler: Handler, hits: Arc<Mutex<Vec<(String, Vec<u8>)>>>) {
    let (path, body) = read_request(&mut socket).await;
    hits.lock().unwrap().push((path.clone(), body.clone()));
    let reply = handler(&path, &body);
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        reply.status,
        if reply.status < 400 { "OK" } else { "Error" },
        reply.content_type,
        reply.body.len()
    );
    let _ = socket.write_all(head.as_bytes()).await;
    let _ = socket.write_all(&reply.body).await;
    let _ = socket.shutdown().await;
}

async fn read_request(socket: &mut TcpStream) -> (String, Vec<u8>) {
    let mut data = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = match socket.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        data.extend_from_slice(&buf[..n]);
        let Some(pos) = data.windows(4).position(|window| window == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&data[..pos]).to_string();
        let length = head
            .lines()
            .find_map(|line| {
                let lower = line.to_lowercase();
                lower.strip_prefix("content-length:").and_then(|v| v.trim().parse::<usize>().ok())
            })
            .unwrap_or(0);
        let start = pos + 4;
        while data.len() < start + length {
            match socket.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => data.extend_from_slice(&buf[..n]),
            }
        }
        let path = head
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .unwrap_or("/")
            .to_string();
        let end = (start + length).min(data.len());
        let body = if length > 0 && end > start { data[start..end].to_vec() } else { Vec::new() };
        return (path, body);
    }
    ("/".to_string(), Vec::new())
}

/// A counter the route closures share, for "still running" -> "done" transitions.
pub fn counter() -> Arc<Mutex<HashMap<String, usize>>> {
    Arc::new(Mutex::new(HashMap::new()))
}

pub fn bump(state: &Arc<Mutex<HashMap<String, usize>>>, key: &str) -> usize {
    let mut guard = state.lock().unwrap();
    let entry = guard.entry(key.to_string()).or_insert(0);
    *entry += 1;
    *entry
}

// ------------------------------------------------------------------ real bytes

/// A structurally valid PNG: signature, IHDR, one stored-deflate IDAT, IEND.
pub fn png_bytes(width: u32, height: u32) -> Vec<u8> {
    let mut raw: Vec<u8> = Vec::new();
    for y in 0..height {
        raw.push(0); // filter: none
        for x in 0..width {
            raw.push(((x * 7) % 256) as u8);
            raw.push(((y * 5) % 256) as u8);
            raw.push(180);
        }
    }
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png.extend_from_slice(&chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&chunk(b"IDAT", &zlib_stored(&raw)));
    png.extend_from_slice(&chunk(b"IEND", &[]));
    png
}

fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 12);
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = kind.to_vec();
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (index, slot) in table.iter_mut().enumerate() {
        let mut value = index as u32;
        for _ in 0..8 {
            value = if value & 1 == 1 { 0xedb8_8320 ^ (value >> 1) } else { value >> 1 };
        }
        *slot = value;
    }
    let mut crc = 0xffff_ffffu32;
    for byte in data {
        crc = table[((crc ^ *byte as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for byte in data {
        a = (a + *byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// zlib stream made of uncompressed deflate blocks: no compressor, still valid.
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut index = 0usize;
    while index < data.len() {
        let end = (index + 65_535).min(data.len());
        let slice = &data[index..end];
        let last = end == data.len();
        out.push(if last { 1 } else { 0 });
        let len = slice.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(slice);
        index = end;
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// A minimal but structurally valid MP4: ftyp + moov (mvhd, one empty avc1 track) + mdat.
/// Enough for `<video>` to load metadata; the tests assert on the file, not on playback.
pub fn mp4_bytes() -> Vec<u8> {
    let mut ftyp = Vec::new();
    ftyp.extend_from_slice(b"isom");
    ftyp.extend_from_slice(&0x200u32.to_be_bytes());
    ftyp.extend_from_slice(b"isomiso2avc1mp41");

    let mut mvhd = Vec::new();
    mvhd.extend_from_slice(&[0, 0, 0, 0]); // version 0 + flags
    mvhd.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]); // creation
    mvhd.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]); // modification
    mvhd.extend_from_slice(&1000u32.to_be_bytes()); // timescale
    mvhd.extend_from_slice(&1000u32.to_be_bytes()); // duration
    mvhd.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate
    mvhd.extend_from_slice(&0x0100u16.to_be_bytes()); // volume
    mvhd.extend_from_slice(&[0; 10]);
    mvhd.extend_from_slice(&matrix());
    mvhd.extend_from_slice(&[0; 24]);
    mvhd.extend_from_slice(&2u32.to_be_bytes()); // next track id

    let mut tkhd = Vec::new();
    tkhd.extend_from_slice(&[0, 0, 0, 3]); // version 0, flags: enabled|in movie
    tkhd.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
    tkhd.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
    tkhd.extend_from_slice(&1u32.to_be_bytes()); // track id
    tkhd.extend_from_slice(&[0; 4]);
    tkhd.extend_from_slice(&1000u32.to_be_bytes()); // duration
    tkhd.extend_from_slice(&[0; 8]);
    tkhd.extend_from_slice(&[0, 0]); // layer
    tkhd.extend_from_slice(&[0, 0]); // alternate group
    tkhd.extend_from_slice(&[0, 0]); // volume (video)
    tkhd.extend_from_slice(&[0, 0]);
    tkhd.extend_from_slice(&matrix());
    tkhd.extend_from_slice(&(832u32 << 16).to_be_bytes());
    tkhd.extend_from_slice(&(480u32 << 16).to_be_bytes());

    let mut mdhd = Vec::new();
    mdhd.extend_from_slice(&[0, 0, 0, 0]);
    mdhd.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
    mdhd.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
    mdhd.extend_from_slice(&1000u32.to_be_bytes());
    mdhd.extend_from_slice(&1000u32.to_be_bytes());
    mdhd.extend_from_slice(&0x55c4u16.to_be_bytes());
    mdhd.extend_from_slice(&[0, 0]);

    let mut hdlr = Vec::new();
    hdlr.extend_from_slice(&[0, 0, 0, 0]);
    hdlr.extend_from_slice(&[0, 0, 0, 0]);
    hdlr.extend_from_slice(b"vide");
    hdlr.extend_from_slice(&[0; 12]);
    hdlr.extend_from_slice(b"Weft\0");

    let mut vmhd = Vec::new();
    vmhd.extend_from_slice(&[0, 0, 0, 1]);
    vmhd.extend_from_slice(&[0; 8]);

    let mut dref = Vec::new();
    dref.extend_from_slice(&[0, 0, 0, 0]);
    dref.extend_from_slice(&1u32.to_be_bytes());
    dref.extend_from_slice(&boxed(b"url ", &[0, 0, 0, 1]));

    let mut stsd = Vec::new();
    stsd.extend_from_slice(&[0, 0, 0, 0]);
    stsd.extend_from_slice(&1u32.to_be_bytes());
    let mut avc1 = Vec::new();
    avc1.extend_from_slice(&[0; 6]);
    avc1.extend_from_slice(&1u16.to_be_bytes());
    avc1.extend_from_slice(&[0; 16]);
    avc1.extend_from_slice(&832u16.to_be_bytes());
    avc1.extend_from_slice(&480u16.to_be_bytes());
    avc1.extend_from_slice(&[0; 50]);
    stsd.extend_from_slice(&boxed(b"avc1", &avc1));

    let stbl = boxed(
        b"stbl",
        &[
            boxed(b"stsd", &stsd),
            boxed(b"stts", &[0, 0, 0, 0, 0, 0, 0, 0]),
            boxed(b"stsc", &[0, 0, 0, 0, 0, 0, 0, 0]),
            boxed(b"stsz", &[0, 0, 0, 0, 0, 0, 0, 0]),
            boxed(b"stco", &[0, 0, 0, 0, 0, 0, 0, 0]),
        ]
        .concat(),
    );
    let minf = boxed(b"minf", &[boxed(b"vmhd", &vmhd), boxed(b"dinf", &boxed(b"dref", &dref)), stbl].concat());
    let mdia = boxed(b"mdia", &[boxed(b"mdhd", &mdhd), boxed(b"hdlr", &hdlr), minf].concat());
    let trak = boxed(b"trak", &[boxed(b"tkhd", &tkhd), mdia].concat());
    let moov = boxed(b"moov", &[boxed(b"mvhd", &mvhd), trak].concat());
    let mdat = boxed(b"mdat", &[]);

    [boxed(b"ftyp", &ftyp), moov, mdat].concat()
}

fn matrix() -> [u8; 36] {
    let mut out = [0u8; 36];
    let values: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];
    for (index, value) in values.iter().enumerate() {
        out[index * 4..index * 4 + 4].copy_from_slice(&value.to_be_bytes());
    }
    out
}

fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 8);
    out.extend_from_slice(&((payload.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    out
}

/// The OpenAI Images answer with a base64 payload.
pub fn openai_b64(png: &[u8]) -> Value {
    json!({"created": 1, "data": [{"b64_json": b64_encode(png)}]})
}

pub fn b64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(triple >> 18) as usize & 0x3f] as char);
        out.push(ALPHABET[(triple >> 12) as usize & 0x3f] as char);
        out.push(if chunk.len() > 1 { ALPHABET[(triple >> 6) as usize & 0x3f] as char } else { '=' });
        out.push(if chunk.len() > 2 { ALPHABET[triple as usize & 0x3f] as char } else { '=' });
    }
    out
}

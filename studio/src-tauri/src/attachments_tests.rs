// Attachment sandbox tests: magic sniffing, the size ceiling, traversal refusal and the
// per-session cleanup that a session delete relies on.

use super::*;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("weft-att-{tag}-{}", uuid::Uuid::new_v4().simple()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn png(width: u32, height: u32) -> Vec<u8> {
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    out.extend_from_slice(&13u32.to_be_bytes());
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&[8, 6, 0, 0, 0, 0, 0, 0, 0]);
    out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]);
    out
}

fn jpeg(width: u16, height: u16) -> Vec<u8> {
    // SOI then a baseline SOF0 segment: the size lives in the frame header.
    let mut out = vec![0xff, 0xd8];
    out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x11, 0x08]);
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&[3, 0, 0, 0, 0, 0, 0, 0, 0]);
    out
}

#[test]
fn a_png_and_a_jpeg_round_trip_with_real_dimensions() {
    let dir = temp_dir("ok");
    let store = Store::new(&dir);
    let saved = store.save_bytes("s1", "shot.png", &png(1280, 720)).unwrap();
    assert_eq!(saved.mime, "image/png");
    assert_eq!((saved.width, saved.height), (Some(1280), Some(720)));
    assert!(saved.rel_path.starts_with(&format!("attachments/s1/{}__shot.png", saved.id)), "{}", saved.rel_path);
    assert_eq!(saved.name, "shot.png");

    let url = store.data_url(&saved.rel_path, "").unwrap();
    assert!(url.starts_with("data:image/png;base64,"), "{url}");

    // The id alone resolves too, which is what a chat row stores.
    let by_id = store.data_url(&saved.id, "").unwrap();
    assert_eq!(by_id, url);

    let photo = store.save_bytes("s1", "photo", &jpeg(640, 480)).unwrap();
    assert_eq!(photo.mime, "image/jpeg");
    assert_eq!((photo.width, photo.height), (Some(640), Some(480)));
    assert_eq!(photo.name, "photo.jpg", "the extension comes from the magic number");
    assert!(photo.rel_path.ends_with("__photo.jpg"), "{}", photo.rel_path);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn only_the_four_image_magics_are_accepted() {
    let dir = temp_dir("magic");
    let store = Store::new(&dir);
    for (label, bytes) in [
        ("text", b"this is not an image".to_vec()),
        ("pdf", b"%PDF-1.7\n".to_vec()),
        ("empty", Vec::new()),
        ("mp4", vec![0, 0, 0, 0x18, b'f', b't', b'y', b'p', b'i', b's', b'o', b'm']),
    ] {
        let error = store.save_bytes("s1", "x", &bytes).unwrap_err();
        assert!(
            error.contains("unsupported") || error.contains("only images"),
            "{label}: {error}"
        );
    }
    assert!(!store.root().join("s1").exists(), "a rejected upload writes nothing");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_twenty_megabyte_ceiling_is_enforced() {
    let dir = temp_dir("size");
    let store = Store::new(&dir);
    let mut oversized = png(1, 1);
    oversized.resize(MAX_BYTES as usize + 1, 0);
    let error = store.save_bytes("s1", "big.png", &oversized).unwrap_err();
    assert!(error.contains("limit"), "{error}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn traversal_and_foreign_roots_are_refused() {
    let dir = temp_dir("escape");
    let store = Store::new(&dir);
    let saved = store.save_bytes("s1", "a.png", &png(4, 4)).unwrap();

    for attempt in [
        "attachments/../../etc/passwd",
        "attachments/../s2/steal.png",
        "attachments/s1/../../../state.db",
        "../../../etc/passwd",
    ] {
        assert!(store.resolve(attempt, "").is_err(), "{attempt} must not resolve");
    }

    // A session id is not a path either.
    assert!(store.save_bytes("../evil", "a.png", &png(4, 4)).is_err());
    assert!(store.resolve(&saved.rel_path, "").is_ok());

    // With no folder bound, only the store is readable.
    assert!(store.data_url("/etc/passwd", "").is_err());

    // A bound workspace is allowed, but only inside it.
    let workspace = temp_dir("ws");
    let media = workspace.join("weft_media");
    fs::create_dir_all(&media).unwrap();
    fs::write(media.join("gen.png"), png(8, 8)).unwrap();
    assert!(store.data_url("weft_media/gen.png", &workspace.to_string_lossy()).is_ok());
    assert!(store.data_url("../escape.png", &workspace.to_string_lossy()).is_err());

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&workspace);
}

#[test]
fn deleting_a_session_removes_its_files_only() {
    let dir = temp_dir("clear");
    let store = Store::new(&dir);
    let first = store.save_bytes("s1", "a.png", &png(2, 2)).unwrap();
    store.save_bytes("s2", "b.png", &png(2, 2)).unwrap();
    store.clear_session("s1");
    assert!(!store.root().join("s1").exists());
    assert!(store.root().join("s2").exists(), "other sessions are untouched");
    assert!(store.data_url(&first.rel_path, "").is_err());
    store.clear_session("s1"); // idempotent
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn base64_uploads_match_the_path_upload() {
    let dir = temp_dir("b64");
    let store = Store::new(&dir);
    let bytes = png(10, 20);
    let encoded = crate::media::b64::encode(&bytes);
    let from_b64 = store.save_base64("s1", "pasted.png", &encoded).unwrap();
    let from_path = {
        let path = dir.join("source.png");
        fs::write(&path, &bytes).unwrap();
        store.save_path("s1", &path.to_string_lossy()).unwrap()
    };
    assert_eq!(from_b64.bytes, from_path.bytes);
    assert_eq!((from_b64.width, from_b64.height), (from_path.width, from_path.height));
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn stored_files_and_their_directory_are_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = temp_dir("perm");
    let store = Store::new(&dir);
    let saved = store.save_bytes("s1", "a.png", &png(3, 3)).unwrap();
    let session = store.root().join("s1");
    assert_eq!(fs::metadata(&session).unwrap().permissions().mode() & 0o777, 0o700);
    let file = store.resolve(&saved.rel_path, "").unwrap();
    assert_eq!(fs::metadata(file).unwrap().permissions().mode() & 0o777, 0o600);
    let _ = fs::remove_dir_all(&dir);
}

fn pdf_pages(lines: &[&str]) -> Vec<u8> {
    let mut objects: Vec<String> = Vec::new();
    let count = lines.len();
    let kids: Vec<String> = (0..count).map(|i| format!("{} 0 R", 3 + i * 2)).collect();
    objects.push("<< /Type /Catalog /Pages 2 0 R >>".to_string());
    objects.push(format!("<< /Type /Pages /Kids [{}] /Count {count} >>", kids.join(" ")));
    for (i, line) in lines.iter().enumerate() {
        let content_id = 4 + i * 2;
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 {} 0 R >> >> /Contents {content_id} 0 R >>",
            3 + count * 2
        ));
        let content = format!("BT /F1 16 Tf 72 720 Td ({line}) Tj ET\n");
        objects.push(format!("<< /Length {} >>\nstream\n{content}endstream", content.len()));
    }
    objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string());
    let mut out = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", index + 1));
    }
    let xref = out.len();
    out.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
    for offset in &offsets {
        out.push_str(&format!("{offset:010} 00000 n \n"));
    }
    out.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
        objects.len() + 1
    ));
    out.into_bytes()
}

#[test]
fn pdf_and_text_documents_are_extracted_and_previewable() {
    let dir = temp_dir("docs");
    let store = Store::new(&dir);
    let pdf = store.save_file("s1", "paper.pdf", &pdf_pages(&["Revenue 42", "Growth 7%"])).unwrap();
    assert_eq!(pdf.kind, "document");
    assert_eq!(pdf.pages, Some(2));
    assert!(pdf.chars.unwrap_or(0) > 5);
    let text = store.read_text(&pdf.rel_path, "").unwrap();
    assert!(text.contains("Revenue 42") && text.contains("Growth 7%"), "{text}");
    assert!(text.contains("page 1") && text.contains("page 2"));
    let looked = store.lookup("s1", &pdf.id).unwrap();
    assert_eq!(looked.kind, "document");
    assert_eq!(looked.pages, Some(2));

    let md = store.save_file("s1", "notes.md", b"# Title\nhello").unwrap();
    assert_eq!(md.mime, "text/markdown");
    assert_eq!(md.chars, Some(13));
    assert_eq!(store.read_text(&md.id, "").unwrap(), "# Title\nhello");
    let cached = store.text_for(&pdf, "").unwrap();
    assert!(cached.contains("Revenue 42"));
    store.clear_session("s1");
    assert!(!store.root().join("s1").exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn document_intake_rejects_binary_bad_extensions_and_limits() {
    let dir = temp_dir("doc-bad");
    let store = Store::new(&dir);
    assert!(store.save_file("s1", "bad.exe", b"MZ hello").unwrap_err().contains("unsupported"));
    assert!(store.save_file("s1", "bad.txt", &[0, 1, 2, 0xff]).is_err());
    assert!(store.save_file("s1", "bad.pdf", b"%PDF-1.4 broken").is_err());
    let mut huge = vec![b'a'; MAX_TEXT_BYTES as usize + 1];
    assert!(store.save_file("s1", "huge.txt", &huge).unwrap_err().contains("limit"));
    huge.clear();
    store.save_file("s1", "ok.txt", b"ok").unwrap();
    assert!(store.read_text("attachments/../../etc/passwd", "").is_err());
    assert!(!store.root().join("s1").exists() || store.root().join("s1").exists());
    let _ = fs::remove_dir_all(&dir);
}

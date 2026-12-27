use super::*;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageFormat, RgbImage};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicUsize, Ordering};

/// An encoder that notes its lines in `lines` and writes a small file for each picture.
const GOOD: &str = r#"
    echo "READY 4"
    while read -r c img out; do
        echo "$c $img $out" >> lines
        [ "$c" = QUIT ] && exit
        printf x > "$out"
        echo "OK 7 7 1 3"
    done"#;

fn sh(script: &str) -> Vec<String> {
    ["/bin/sh", "-c", script].map(String::from).to_vec()
}

fn made(script: &str) -> Encoder {
    let spawn = Spawn { args: sh(script), fallback: None, env: vec![], log: None };
    Encoder::new(spawn, |c| c.spawn()).unwrap()
}

fn started(script: &str) -> Encoder {
    let e = made(script);
    e.start().unwrap();
    e
}

fn bytes(b: &[u8]) -> ImageSource {
    ImageSource::Bytes(Arc::new(b.to_vec()))
}

#[test]
fn an_uploaded_picture_is_the_one_that_was_sent() {
    let dir = std::env::temp_dir().join(format!("sfnx-test-{}", random_name()));
    let store = crate::files::Files::open(crate::files::Settings { dir: dir.clone(), max_bytes: 1 << 20, idle_s: 3600 }).unwrap();
    let mut webp = vec![];
    WebPEncoder::new_lossless(&mut webp).write_image(&halves(8, 4), 8, 4, ExtendedColorType::Rgb8).unwrap();
    let copies = GOOD.replace("printf x > \"$out\"", "cp \"$img\" \"$out\"");
    for data in [b"BM\nas it came\n".to_vec(), webp] {
        let e = started(&copies);
        let f = store.add("a", "vision", &data, None).unwrap();
        let got = all(&e, &[ImageSource::Stored(f.clone())]).unwrap();
        assert_eq!(fs::read(&got[0].0).unwrap(), normalize(&data).unwrap().into_owned());
        assert_eq!(all(&e, &[bytes(&data)]).unwrap(), got);
        assert!(store.delete(&f.id).unwrap());
        assert_eq!(all(&e, &[ImageSource::Stored(f.clone())]).unwrap(), got, "it is not read again");
        assert_eq!(encoded_lines(&e), 1);
        e.shutdown();
        let e = started(GOOD);
        assert!(matches!(all(&e, &[ImageSource::Stored(f)]), Err(Error::NoFile { .. })));
        e.shutdown();
    }
    fs::remove_dir_all(dir).unwrap();
}

/// A picture the encoder reads itself.
fn bmp(n: usize) -> ImageSource {
    bytes(format!("BM picture {n}").as_bytes())
}

fn all(e: &Encoder, s: &[ImageSource]) -> Result<Vec<Encoded>> {
    e.encode_all(s, &Cancel::default())
}

fn files(e: &Encoder, ending: &str) -> usize {
    fs::read_dir(&e.dir).unwrap().filter(|f| f.as_ref().unwrap().file_name().to_string_lossy().ends_with(ending)).count()
}

fn encoded_lines(e: &Encoder) -> usize {
    fs::read_to_string(e.dir.join("lines")).unwrap().lines().filter(|l| l.starts_with("ENC ")).count()
}

/// A picture red on its left half, blue on its right.
fn halves(w: u32, h: u32) -> RgbImage {
    RgbImage::from_fn(w, h, |x, _| image::Rgb(if x < w / 2 { [200, 30, 30] } else { [30, 30, 200] }))
}

fn exif(turn: u16) -> Vec<u8> {
    let mut e = b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01".to_vec();
    e.extend(turn.to_be_bytes());
    e.extend([0; 6]);
    e
}

fn jpeg(w: u32, h: u32, turn: Option<u16>) -> Vec<u8> {
    let mut out = vec![];
    let mut enc = JpegEncoder::new_with_quality(&mut out, 95);
    if let Some(t) = turn {
        enc.set_exif_metadata(exif(t)).unwrap();
    }
    enc.write_image(&halves(w, h), w, h, ExtendedColorType::Rgb8).unwrap();
    out
}

fn webp(w: u32, h: u32) -> Vec<u8> {
    let mut out = vec![];
    WebPEncoder::new_lossless(&mut out).encode(&halves(w, h), w, h, ExtendedColorType::Rgb8).unwrap();
    out
}

fn why(r: Result<impl Sized>) -> String {
    match r {
        Err(Error::Invalid(m)) => m,
        Err(e) => panic!("{e:?} is not Invalid"),
        Ok(_) => panic!("it was taken"),
    }
}

#[test]
fn a_turned_jpeg_comes_out_upright_as_a_png() {
    for (turn, red_first) in [(6, true), (8, false)] {
        let png = normalize(&jpeg(40, 20, Some(turn))).unwrap().into_owned();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        let im = image::load_from_memory_with_format(&png, ImageFormat::Png).unwrap().into_rgb8();
        assert_eq!(im.dimensions(), (20, 40));
        assert_eq!(im.get_pixel(10, 2)[0] > 100, red_first);
    }
}

#[test]
fn what_the_encoder_reads_passes_through() {
    let broken = b"\xff\xd8\xffnot a jpeg".to_vec();
    for data in [jpeg(40, 20, None), jpeg(40, 20, Some(1)), broken, b"\x89PNG\r\n\x1a\nrest".to_vec(), b"GIF89a".to_vec(), b"BM".to_vec()] {
        assert!(matches!(normalize(&data).unwrap(), Cow::Borrowed(b) if b == data));
    }
}

#[test]
fn a_format_that_is_not_read_is_named() {
    for (data, name) in [
        (&b"\0\0\0\x1cftypavif\0\0\0\0"[..], "AVIF"),
        (b"\0\0\0\x18ftypheic\0\0\0\0", "HEIC"),
        (b"\0\0\x01\0\x01\0", "ICO"),
        (b"II*\0\x08\0\0\0", "TIFF"),
        (b"MM\0*\0\0\0\x08", "TIFF"),
        (b"P6\n1 1\n255\n\0\0\0", "PPM"),
        (b"\0\0\0\x0cjP  \r\n\x87\n", "JPEG 2000"),
        (b"", "not a picture format this server knows"),
        (b"hello", "not a picture format this server knows"),
    ] {
        let m = why(normalize(data));
        assert!(m.starts_with("the image could not be read (") && m.contains(name), "{m}");
    }
}

#[test]
fn damaged_and_giant_pictures_are_refused() {
    let turned = jpeg(64, 64, Some(6));
    assert!(why(normalize(&turned[..turned.len() - 30])).contains("truncated"));
    // a film after the picture, as phones append it, is not the picture's
    assert!(normalize(&[&turned[..], b"ftyp\xff\xda\0\x02film"].concat()).is_ok());
    let w = webp(300, 200);
    why(normalize(&w[..w.len() / 2]));
    // a chunk that says it is 2 GiB long
    let mut long = w.clone();
    long.extend(b"EXIF\xff\xff\xff\x7f");
    let size = (long.len() - 8) as u32;
    long[4..8].copy_from_slice(&size.to_le_bytes());
    assert!(why(normalize(&long)).contains("truncated"));
    // a canvas of 16384 x 16384 in a few bytes
    let mut canvas = b"RIFF\x5a\0\0\0WEBPVP8X\x0a\0\0\0\0\0\0\0\xff\x3f\0\xff\x3f\0".to_vec();
    canvas.extend(&w[12..]);
    why(normalize(&canvas));
    // a turned photo that says it is 60000 x 60000
    let mut wide = turned.clone();
    let at = memchr::memmem::find(&wide, b"\xff\xc0").unwrap();
    wide[at + 5..at + 9].copy_from_slice(&[0xea, 0x60, 0xea, 0x60]);
    why(normalize(&wide));
}

#[test]
fn the_name_is_the_hash_of_what_the_encoder_reads() {
    let e = started(GOOD);
    let (file, tokens) = all(&e, &[bytes(b"BMabc")]).unwrap().remove(0);
    assert_eq!(tokens, 7);
    let sum = "f020f268fa43e71decbaea78f162eb97";
    assert_eq!(file, e.dir.join(format!("{}.sve", sum)));
    assert_eq!(fs::read_to_string(e.dir.join("lines")).unwrap(), format!("ENC {0}.img {0}.sve\n", sum));
    assert_eq!(files(&e, ".img"), 0);
    e.shutdown();
}

#[test]
fn a_converted_picture_is_converted_and_encoded_once() {
    let e = started(GOOD);
    let data = webp(30, 20);
    let first = all(&e, &[bytes(&data), bytes(&data)]).unwrap();
    assert_eq!(first[0], first[1]);
    assert!(lock(&e.cache)[0].sent.is_some());
    // the same pixels sent as the PNG itself are the same picture
    let png = normalize(&data).unwrap().into_owned();
    assert_eq!(all(&e, &[bytes(&png)]).unwrap()[0], first[0]);
    assert_eq!(encoded_lines(&e), 1);
    e.shutdown();
}

#[test]
fn a_removed_work_folder_is_made_again() {
    let e = made(GOOD);
    lock(&e.cache).push(Kept { key: "k".into(), sent: None, file: e.dir.join("k.sve"), tokens: 4 });
    e.ensure_dir(&mut lock(&e.cache)).unwrap();
    assert_eq!(lock(&e.cache).len(), 1); // an existing folder and its cache are left alone
    fs::remove_dir(&e.dir).unwrap();
    e.start().unwrap();
    assert!(e.dir.is_dir() && lock(&e.cache).is_empty());
    all(&e, &[bmp(0)]).unwrap();
    fs::remove_dir_all(&e.dir).unwrap();
    assert!(matches!(e.find(|_| true), Err(Error::EngineDied(_))) && e.dir.is_dir()); // the encoder still has the old one
    e.shutdown();
}

#[test]
fn a_busy_card_is_named() {
    let m = start_error("cudaMemGetInfo failed (CUDA-capable device(s) is/are busy or unavailable), returning 0/0", None);
    assert!(m.contains("Exclusive_Process") && m.contains("nvidia-smi") && m.contains("did not start"));
    let log = std::env::temp_dir().join(format!("sfnx-test-{}.log", random_name()));
    fs::write(&log, "x".repeat(40000) + "\ncudaMalloc failed: CUDA-capable device(s) is/are Busy or unavailable\n").unwrap();
    assert!(start_error("load_hparams: something", Some(&log)).contains("Exclusive_Process"));
    fs::remove_file(&log).unwrap();
    assert_eq!(start_error("ERR no mmproj\n", None), "the vision encoder did not start: ERR no mmproj");
    let e = made("echo 'cudaMalloc failed: CUDA-capable device(s) is/are busy or unavailable'; exec sleep 60");
    assert!(e.start().unwrap_err().to_string().contains("Exclusive_Process"));
    e.shutdown();
}

#[test]
fn a_silent_encoder_is_ended() {
    let mut e = made("exec sleep 60");
    e.ready_s = Some(Duration::from_millis(300));
    let m = e.start().unwrap_err().to_string();
    assert!(m.starts_with("the vision encoder did not start: it said nothing for"), "{m}");
    assert!(!e.alive());
    e.shutdown();

    let mut e = made("echo READY; read a; exec sleep 60");
    e.encode_s = Some(Duration::from_millis(300));
    e.start().unwrap();
    let p = e.running().unwrap();
    assert!(why(all(&e, &[bmp(0)])).starts_with("the image could not be read: it said nothing for"));
    // each ended at its limit, the one started for the second try too: the next request starts a fresh one
    assert!(p.wait(Duration::from_secs(5)) && e.running().unwrap().wait(Duration::from_secs(5)) && !e.alive());
    assert!(why(all(&e, &[bmp(0)])).starts_with("the image was not tried again"));
    assert_eq!(files(&e, ".img"), 0);
    e.shutdown();
}

#[test]
fn the_encoders_refusal_and_its_end() {
    let e = started("echo READY; read a; echo 'ERR no image chunk'; read a; echo OK; read a");
    assert_eq!(why(all(&e, &[bmp(0)])), "the image could not be read: no image chunk");
    assert!(why(all(&e, &[bmp(0)])).contains("the encoder answered"));
    // it stops, and the one started in its place refuses the picture
    assert_eq!(why(all(&e, &[bmp(0)])), "the image could not be read: no image chunk");
    assert_eq!(files(&e, ".img"), 0);
    e.shutdown();
}

#[test]
fn an_encoder_that_stops_costs_no_other_picture() {
    // the first one stops at its first picture, whichever that is
    let e = started("echo READY; read a; [ -e once ] || { touch once; exit; }; echo 'OK 7'; read a; echo 'OK 8'; read a");
    assert_eq!(all(&e, &[bmp(0), bmp(1)]).unwrap().iter().map(|p| p.1).collect::<Vec<_>>(), [7, 8]);
    e.shutdown();

    // a picture it always stops on is refused, and the next one is read
    let e = started("echo READY; while read a; do set -- $a; grep -q BAD $2 && exit; echo 'OK 7'; done");
    let ImageSource::Bytes(good) = bmp(0) else { unreachable!() };
    assert_eq!(why(all(&e, &[bytes(&[&good[..], b"BAD"].concat())])), "the image could not be read: the vision encoder stopped");
    assert_eq!(all(&e, &[bmp(1)]).unwrap()[0].1, 7);
    let running = e.running().unwrap();
    // and it is not tried again when the conversation comes back with it
    assert_eq!(why(all(&e, &[bytes(&[&good[..], b"BAD"].concat())])), "the image was not tried again: the vision encoder stopped on it twice in the last minutes");
    assert!(Arc::ptr_eq(&running, &e.running().unwrap()) && e.alive());
    e.shutdown();
}

#[test]
fn an_encoder_that_does_not_come_back_is_the_servers_fault() {
    let e = started("[ -e once ] && exit; touch once; echo READY; read a");
    assert!(matches!(all(&e, &[bmp(0)]), Err(Error::EngineDied(m)) if m.starts_with("the vision encoder failed to start: ")));
    e.shutdown();
}

#[test]
fn a_temp_dir_with_a_space_is_refused() {
    let base = std::env::temp_dir().join(format!("sfnx-test-{}", random_name()));
    let spaced = base.join("John Smith");
    fs::create_dir_all(&spaced).unwrap();
    assert!(why(work_dir(std::slice::from_ref(&spaced))).contains("TMPDIR"));
    assert_eq!(fs::read_dir(&spaced).unwrap().count(), 0);
    // one that is missing is passed over
    let d = work_dir(&[base.join("missing"), base.clone()]).unwrap();
    assert_eq!(d.parent(), Some(base.as_path()));
    assert_eq!(fs::metadata(&d).unwrap().permissions().mode() & 0o777, 0o700);
    fs::remove_dir_all(&base).unwrap();
}

#[test]
fn a_request_keeps_all_its_pictures() {
    let e = started(GOOD);
    let done = all(&e, &(0..70).map(bmp).collect::<Vec<_>>()).unwrap();
    assert!(done.len() == 70 && done.iter().all(|(p, _)| p.exists()));
    // the next request's picture shrinks the cache back to 64, oldest first
    let (p, _) = all(&e, &[bmp(100)]).unwrap().remove(0);
    assert!(p.exists() && !done[0].0.exists() && !done[6].0.exists() && done[7].0.exists());
    assert_eq!((lock(&e.cache).len(), files(&e, ".sve")), (64, 64));
    // one that is used again is no longer the oldest
    all(&e, &[bmp(7), bmp(101)]).unwrap();
    assert!(done[7].0.exists() && !done[8].0.exists());
    e.shutdown();
}

#[test]
fn restart_unload_and_shutdown() {
    let e = made(GOOD);
    assert!(!e.alive());
    e.restart().unwrap();
    assert!(e.alive());
    let (file, _) = all(&e, &[bmp(0)]).unwrap().remove(0);
    let old = e.running().unwrap();
    e.restart().unwrap();
    assert!(old.wait(Duration::from_secs(5)) && e.alive());
    e.unload();
    assert!(!e.alive() && file.exists());
    assert!(fs::read_to_string(e.dir.join("lines")).unwrap().ends_with("QUIT  \n"));
    // the cached picture needs no encoder; a new one starts it
    all(&e, &[bmp(0)]).unwrap();
    assert!(!e.alive());
    all(&e, &[bmp(1)]).unwrap();
    assert!(e.alive());
    e.shutdown();
    assert!(!e.alive() && !e.dir.exists());
}

#[test]
fn a_failed_start_leaves_nothing_running() {
    let e = made("echo $$ > pid; echo oops; exec sleep 60");
    assert_eq!(e.restart().unwrap_err().to_string(), "the vision encoder did not start: oops");
    assert!(!e.alive());
    let pid: i32 = fs::read_to_string(e.dir.join("pid")).unwrap().trim().parse().unwrap();
    // SAFETY: signal 0 only asks whether the process exists
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
    e.shutdown();
    let e = made(GOOD);
    lock(&e.commands).args = vec!["/no/such/encoder".into()];
    assert!(e.start().unwrap_err().to_string().contains("/no/such/encoder"));
    e.shutdown();
}

#[test]
fn the_cpu_reader_takes_over_for_good() {
    let e = made("echo 'ERR this picture reader found no CUDA GPU'; exit 3");
    lock(&e.commands).fallback = Some(sh(GOOD));
    e.start().unwrap();
    assert!(e.alive());
    assert_eq!(lock(&e.commands).args, sh(GOOD));
    e.restart().unwrap();
    all(&e, &[bmp(0)]).unwrap();
    e.shutdown();
}

#[test]
fn base64_with_white_space_only() {
    for (text, want) in [
        ("QUJD", Some(&b"ABC"[..])),
        ("QU\nJD", Some(b"ABC")),
        ("QUI=", Some(b"AB")),
        ("QUI", None),
        ("Q", None),
        ("QQ==%3D", None),
        ("", Some(b"")),
        ("QUI=, ", None),
        (" QU\r\n\tI= ", Some(b"AB")),
    ] {
        assert_eq!(from_base64(text).ok().as_deref(), want, "{text:?}");
    }
}

#[test]
fn a_client_that_left_encodes_nothing_more() {
    let e = started(GOOD);
    let cancel = Cancel::default();
    cancel.set();
    assert!(matches!(e.encode_all(&[bmp(0)], &cancel), Err(Error::ClientGone)));
    assert!(!e.dir.join("lines").exists());
    e.shutdown();
}

#[test]
fn where_a_picture_may_come_from() {
    let f = std::env::temp_dir().join(format!("sfnx-test-{}.png", random_name()));
    fs::write(&f, b"\x89PNG\r\n\x1a\n").unwrap();
    let name = f.to_str().unwrap().to_owned();
    for s in [name.clone(), format!("file://{name}"), "data:image/png;base64,iVBORw0KGgo=".into()] {
        assert_eq!(load(&s).unwrap(), b"\x89PNG\r\n\x1a\n", "{s}");
    }
    assert!(why(load(&format!("file://host{name}"))).contains("file://host"));
    for s in ["data:image/png", "data:image/png;base64,abcde", "data:image/png;base64,abcé"] {
        assert!(why(load(s)).starts_with("the image's data: URL could not be read ("));
    }
    fs::set_permissions(&f, fs::Permissions::from_mode(0)).unwrap();
    if fs::read(&f).is_err() {
        assert!(why(load(&name)).starts_with(&format!("the image could not be read from {name} (")));
    }
    fs::remove_file(&f).unwrap();
    for s in ["", "file://", "/no/such/file", "/tmp", "a\0b", "file://localhost/no", "ftp://x/y"] {
        assert_eq!(why(load(s)), "an image must be a data: URL, an http(s) URL or a local file path", "{s:?}");
    }
}

/// A server for `answer(path)`'s raw responses; the requests it saw are counted.
fn serve(answer: fn(&str, u16) -> Vec<u8>) -> (u16, Arc<AtomicUsize>, Arc<Mutex<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (seen, last) = (Arc::new(AtomicUsize::new(0)), Arc::new(Mutex::new(String::new())));
    let (count, head) = (seen.clone(), last.clone());
    std::thread::spawn(move || {
        for mut c in listener.incoming().flatten() {
            let mut text = String::new();
            let mut lines = BufReader::new(c.try_clone().unwrap());
            while !text.ends_with("\r\n\r\n") && lines.read_line(&mut text).unwrap_or(0) > 0 {}
            count.fetch_add(1, Ordering::SeqCst);
            let answer = answer(text.split(' ').nth(1).unwrap_or(""), port);
            *lock(&head) = text;
            let _ = c.write_all(&answer);
            // not by closing alone: another test's child, forked just now, may hold the socket too
            let _ = c.shutdown(std::net::Shutdown::Write);
        }
    });
    (port, seen, last)
}

#[test]
fn a_url_is_read_up_to_the_cap() {
    let (port, seen, last) = serve(|path, port| {
        let body = |n: usize, length: bool| {
            let length = if length { format!("Content-Length: {n}\r\n") } else { String::new() };
            [format!("HTTP/1.1 200 OK\r\n{length}Connection: close\r\n\r\n").into_bytes(), vec![b'x'; n]].concat()
        };
        match path {
            "/small" => body(100, false),
            "/small?length" => body(100, true),
            "/exact" => body(1000, false),
            "/big" => body(5000, false),
            "/big?length" => body(5000, true),
            "/moved" => format!("HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{port}/small\r\nContent-Length: 0\r\n\r\n").into_bytes(),
            "/near" => b"HTTP/1.1 308 Permanent Redirect\r\nLocation: small\r\nContent-Length: 0\r\n\r\n".to_vec(),
            "/loop" => b"HTTP/1.1 302 Found\r\nLocation: /loop\r\nContent-Length: 0\r\n\r\n".to_vec(),
            "/file" => b"HTTP/1.1 302 Found\r\nLocation: file:///etc/passwd\r\nContent-Length: 0\r\n\r\n".to_vec(),
            "/garbage" => b"garbage\r\n\r\n".to_vec(),
            _ => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec(),
        }
    });
    let get = |path: &str| fetch(&format!("http://127.0.0.1:{port}{path}"), 1000);
    for path in ["/small", "/small?length", "/moved", "/near"] {
        assert_eq!(get(path).unwrap(), [b'x'; 100], "{path}");
    }
    assert!(lock(&last).to_lowercase().contains("user-agent: sfnx\r\n"));
    assert_eq!(get("/exact").unwrap().len(), 1000);
    for path in ["/big", "/big?length"] {
        assert!(why(get(path)).starts_with("the image URL's file is over"));
    }
    assert_eq!(why(get("/missing")), "the image URL could not be read: HTTP 404 Not Found");
    let before = seen.load(Ordering::SeqCst);
    why(get("/loop"));
    assert_eq!(seen.load(Ordering::SeqCst) - before, 11); // 10 redirects are followed
    for path in ["/file", "/garbage"] {
        assert!(why(get(path)).starts_with("the image URL could not be read: "));
    }
    for url in ["http://", "http://127.0.0.1:1/x", "https://no-such-host.invalid/x", "http://a b/"] {
        assert!(why(load(url)).starts_with("the image URL could not be read: "), "{url}");
    }
}

#[test]
fn start_uses_the_servers_own_spawn() {
    let v = start(Spawn { args: sh(GOOD), fallback: None, env: vec![("A".into(), "b".into())], log: None }, |v| assert!(!v.alive())).unwrap();
    assert!(v.alive());
    let one = v.encode_all(&[bmp(0)], &Cancel::default()).unwrap();
    assert_eq!(one[0].0.parent().unwrap(), v.dir());
    v.shutdown();
    assert!(!v.alive() && !v.dir().exists());
}

/// A temp cleaner takes files by their age, one at a time, or the folder whole.
#[test]
fn a_picture_whose_file_was_deleted_is_encoded_again() {
    let e = started(GOOD);
    let file = all(&e, &[bmp(1)]).unwrap()[0].0.clone();
    fs::remove_file(&file).unwrap();
    let p = e.running().unwrap();
    assert!(all(&e, &[bmp(1)]).unwrap()[0].0.is_file());
    assert!(Arc::ptr_eq(&p, &e.running().unwrap()));
    fs::remove_dir_all(&e.dir).unwrap();
    assert!(all(&e, &[bmp(1)]).unwrap()[0].0.is_file());
    assert!(!Arc::ptr_eq(&p, &e.running().unwrap())); // the old one worked in the deleted folder
    e.shutdown();
}

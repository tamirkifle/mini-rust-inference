//! Header counts for the three files in `models/`, against what llama.cpp
//! reports. Skipped when they are absent; models/ is a gitignored symlink.

use inferrs::gguf::{Cursor, Header, Mapping, Metadata, TensorTable, Value};

// Tensor count, metadata count, read off `llm <model> --tensors`.
const EXPECTED: &[(&str, u64, u64)] = &[
    ("Llama-160M-Chat-v1.Q8_0.gguf", 111, 38),
    ("SmolLM2-135M-Instruct-Q8_0.gguf", 272, 37),
    ("tinyllama-1.1b-chat-v1.0.Q8_0.gguf", 201, 23),
];

#[test]
fn header_counts_match_llama_cpp() {
    let mut seen = 0;
    for &(name, tensors, metadata) in EXPECTED {
        let path = format!("models/{name}");
        if !std::path::Path::new(&path).exists() {
            continue;
        }
        let map = Mapping::open(&path).unwrap();
        let header = Header::parse(&mut Cursor::new(&map)).unwrap();
        assert_eq!(header.version, 3, "{name}");
        assert_eq!(
            (header.tensor_count, header.metadata_count),
            (tensors, metadata),
            "{name}"
        );
        seen += 1;
    }
    eprintln!("checked {seen} of {} models", EXPECTED.len());
}

/// Same shape llama.cpp's loader prints, minus the string values it truncates:
/// `key u32 = 22`, `key str`, `key arr[str,32000]`.
fn describe(v: &Value) -> String {
    match v {
        Value::U8(x) => format!("u8 = {x}"),
        Value::I8(x) => format!("i8 = {x}"),
        Value::U16(x) => format!("u16 = {x}"),
        Value::I16(x) => format!("i16 = {x}"),
        Value::U32(x) => format!("u32 = {x}"),
        Value::I32(x) => format!("i32 = {x}"),
        Value::U64(x) => format!("u64 = {x}"),
        Value::I64(x) => format!("i64 = {x}"),
        Value::F32(x) => format!("f32 = {x:.6}"),
        Value::F64(x) => format!("f64 = {x:.6}"),
        Value::Bool(x) => format!("bool = {x}"),
        Value::Str(_) => "str".to_string(),
        Value::Array(a) => {
            let elem = a.first().map_or("str".to_string(), describe);
            format!("arr[{},{}]", elem.split(' ').next().unwrap(), a.len())
        }
    }
}

fn metadata(path: &str) -> Metadata {
    let map = Mapping::open(path).unwrap();
    let mut cur = Cursor::new(&map);
    let header = Header::parse(&mut cur).unwrap();
    Metadata::parse(&mut cur, header.metadata_count).unwrap()
}

/// The fixtures under `tests/data` were transcribed from `llama-cli -v`, so this
/// fails if a key is skipped, mistyped, or an array comes back the wrong length.
#[test]
fn every_key_matches_the_llama_cpp_dump() {
    for &(name, _, _) in EXPECTED {
        let path = format!("models/{name}");
        if !std::path::Path::new(&path).exists() {
            continue;
        }
        let want = std::fs::read_to_string(format!("tests/data/{name}.kv")).unwrap();
        let got: String = metadata(&path)
            .iter()
            .map(|(k, v)| format!("{k} {}\n", describe(v)))
            .collect();
        assert_eq!(got, want, "{name}");
    }
}

#[test]
fn tinyllama_reads_as_a_22_layer_llama() {
    let path = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf";
    if !std::path::Path::new(path).exists() {
        return;
    }
    let meta = metadata(path);
    assert_eq!(meta.str("general.architecture"), Some("llama"));
    assert_eq!(meta.u32("llama.block_count"), Some(22));
    assert_eq!(meta.u32("llama.attention.head_count_kv"), Some(4));
    for (k, v) in meta.iter() {
        eprintln!("{k} = {v}");
    }
}

/// The fixtures under `tests/data` come from `tools/gguf_tensor_table.py`, which
/// reads the spec and not this crate. Names, dtypes and shapes were also diffed
/// against `llm --tensors` in the old repo; offsets it does not print, so those
/// rest on the data section being gapless and ending at the file size.
#[test]
fn the_tensor_table_matches_the_recorded_dump() {
    for &(name, count, _) in EXPECTED {
        let path = format!("models/{name}");
        if !std::path::Path::new(&path).exists() {
            continue;
        }
        let want = std::fs::read_to_string(format!("tests/data/{name}.tensors")).unwrap();
        let map = Mapping::open(&path).unwrap();
        let mut cur = Cursor::new(&map);
        let header = Header::parse(&mut cur).unwrap();
        let meta = Metadata::parse(&mut cur, header.metadata_count).unwrap();
        let table = TensorTable::parse(&mut cur, header.tensor_count, &meta).unwrap();
        assert_eq!(table.len() as u64, count, "{name}");

        let mut got: Vec<String> = table
            .iter()
            .map(|t| {
                let dims: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
                format!(
                    "{} {} [{}] {}\n",
                    t.name,
                    t.dtype.name(),
                    dims.join(","),
                    t.offset
                )
            })
            .collect();
        got.sort();
        assert_eq!(got.concat(), want, "{name}");
    }
}

/// Every byte of the file after the table belongs to exactly one tensor. A wrong
/// alignment or a wrong block size shows up here as a gap or an overlap.
#[test]
fn the_data_section_is_gapless() {
    let path = "models/Llama-160M-Chat-v1.Q8_0.gguf";
    if !std::path::Path::new(path).exists() {
        return;
    }
    let map = Mapping::open(path).unwrap();
    let mut cur = Cursor::new(&map);
    let header = Header::parse(&mut cur).unwrap();
    let meta = Metadata::parse(&mut cur, header.metadata_count).unwrap();
    let table = TensorTable::parse(&mut cur, header.tensor_count, &meta).unwrap();

    let mut spans: Vec<(u64, u64)> = table.iter().map(|t| (t.offset, t.byte_len())).collect();
    spans.sort_unstable();
    let mut next = table.data_start();
    for (start, len) in spans {
        assert_eq!(start, next);
        next = start + len;
    }
    assert_eq!(next, map.len() as u64);
}

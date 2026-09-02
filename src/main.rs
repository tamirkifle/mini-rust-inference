use std::fmt::Write as _;
use std::process::ExitCode;

use inferrs::gguf::{self, Cursor, Error, Header, Mapping, Metadata, TensorTable};
use inferrs::model::{Model, Weights};
use inferrs::tokenizer::Tokenizer;

/// Same default the old engine used; `Model::new` clamps it to the file's own
/// context length.
const MAX_SEQ: usize = 2048;

const USAGE: &str = "\
usage: inferrs <model.gguf> --tensors [--offsets]
       inferrs generate <model.gguf> --prompt <text> [-n <tokens>]
                        [--weights q8|f32] [--dump-logits <path>]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let head = args.first().map(String::as_str);
    let result = match head {
        Some("generate") => generate(&args[1..]),
        Some(path) if !path.starts_with('-') && args.iter().any(|a| a == "--tensors") => {
            tensors(path, args.iter().any(|a| a == "--offsets"))
        }
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("inferrs: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The mapping outlives the cursor, so the caller can hand it to `Weights`.
fn open(path: &str) -> gguf::Result<(Mapping, Header, Metadata, TensorTable)> {
    let map = Mapping::open(path)?;
    let mut cur = Cursor::new(&map);
    let header = Header::parse(&mut cur)?;
    let meta = Metadata::parse(&mut cur, header.metadata_count)?;
    let table = TensorTable::parse(&mut cur, header.tensor_count, &meta)?;
    Ok((map, header, meta, table))
}

fn tensors(path: &str, offsets: bool) -> gguf::Result<()> {
    let (_map, header, meta, table) = open(path)?;

    println!("GGUF File: {path}");
    println!("  Version: {}", header.version);
    if let Some(arch) = meta.str("general.architecture") {
        println!("  Architecture: {arch}");
    }
    if let Some(name) = meta.str("general.name") {
        println!("  Name: {name}");
    }
    println!("  Tensors: {}", table.len());
    println!(
        "  Parameters: {}",
        params(table.iter().map(|t| t.elems()).sum())
    );
    println!("  Size: {}", size(table.iter().map(|t| t.byte_len()).sum()));
    let arch = meta.str("general.architecture").unwrap_or("llama");
    println!(
        "  Layers: {}",
        meta.u32(&format!("{arch}.block_count")).unwrap_or(0)
    );

    println!("\nTensors ({} total):", table.len());
    println!("{:<60} {:>12}  Dtype", "Name", "Shape");
    println!("{}", "-".repeat(90));

    // The table is in file order, which is neither alphabetical nor by layer.
    let mut rows: Vec<_> = table.iter().collect();
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    for t in rows {
        let dims: Vec<String> = t.dims.iter().map(u64::to_string).collect();
        let off = if offsets {
            format!("  {}", t.offset)
        } else {
            String::new()
        };
        let shape = format!("[{}]", dims.join(", "));
        println!("{:<60} {shape:>12}  {}{off}", t.name, t.dtype.name());
    }
    Ok(())
}

/// Greedy decode, and with `--dump-logits` the whole distribution behind every
/// step. That file is the correctness gate: token agreement alone cannot tell a
/// 0.01% logit difference from a wrong kernel.
fn generate(args: &[String]) -> gguf::Result<()> {
    let path = args.first().filter(|a| !a.starts_with('-'));
    let (Some(path), Some(prompt)) = (path, flag(args, "--prompt")) else {
        return Err(Error::BadConfig("generate wants a model path and --prompt"));
    };
    let steps: usize = match flag(args, "-n") {
        Some(v) => v
            .parse()
            .map_err(|_| Error::BadConfig("-n wants a token count"))?,
        None => 16,
    };

    let (map, _, meta, table) = open(path)?;
    let tok = Tokenizer::from_metadata(&meta)?;
    let mut weights = Weights::bind(&meta, &table, &map)?;
    if flag(args, "--weights") == Some("f32") {
        weights.dequantize();
    }
    let mut model = Model::new(weights, MAX_SEQ);

    let prompt_ids = tok.encode(prompt, true);
    let mut logits = model.forward(&prompt_ids, 0).to_vec();
    let (mut out, mut dump) = (Vec::new(), String::new());
    for step in 0..steps {
        // Prefill filled 0..len, so the token sampled at step s lands there.
        let pos = prompt_ids.len() + step;
        let next = argmax(&logits);
        out.push(next);
        // One line per step: the token this distribution produced, then the
        // distribution. `bench/harness/logitcmp.py` and the old engine agree
        // on this format down to the exponent style.
        if flag(args, "--dump-logits").is_some() {
            let _ = write!(dump, "{next}");
            for v in &logits {
                let _ = write!(dump, " {v:.7e}");
            }
            dump.push('\n');
        }
        if next == tok.eos || pos >= model.max_seq() {
            break;
        }
        logits = model.forward(&[next], pos).to_vec();
    }

    if let Some(path) = flag(args, "--dump-logits") {
        std::fs::write(path, dump)?;
    }
    println!("{}", tok.decode(&out));
    Ok(())
}

/// First index wins a tie, which is what llama.cpp's greedy sampler does.
fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let at = args.iter().position(|a| a == name)?;
    args.get(at + 1).map(String::as_str)
}

/// Both of these round the way llama.cpp does: powers of 1000, not 1024, and two
/// decimals. A bare integer below 1000 keeps small test fixtures readable.
fn params(n: u64) -> String {
    match n {
        _ if n >= 1_000_000_000 => format!("{:.2}B", n as f64 / 1e9),
        _ if n >= 1_000_000 => format!("{:.2}M", n as f64 / 1e6),
        _ if n >= 1_000 => format!("{:.2}K", n as f64 / 1e3),
        _ => n.to_string(),
    }
}

fn size(n: u64) -> String {
    match n {
        _ if n >= 1_000_000_000 => format!("{:.2} GB", n as f64 / 1e9),
        _ if n >= 1_000_000 => format!("{:.2} MB", n as f64 / 1e6),
        _ if n >= 1_000 => format!("{:.2} KB", n as f64 / 1e3),
        _ => format!("{n} B"),
    }
}

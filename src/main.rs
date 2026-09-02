use std::process::ExitCode;

use inferrs::gguf::{self, Cursor, Header, Mapping, Metadata, TensorTable};

const USAGE: &str = "usage: inferrs <model.gguf> --tensors [--offsets]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().filter(|a| !a.starts_with('-'));
    let (Some(path), true) = (path, args.iter().any(|a| a == "--tensors")) else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };

    match tensors(path, args.iter().any(|a| a == "--offsets")) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("inferrs: {path}: {e}");
            ExitCode::FAILURE
        }
    }
}

fn tensors(path: &str, offsets: bool) -> gguf::Result<()> {
    let map = Mapping::open(path)?;
    let mut cur = Cursor::new(&map);
    let header = Header::parse(&mut cur)?;
    let meta = Metadata::parse(&mut cur, header.metadata_count)?;
    let table = TensorTable::parse(&mut cur, header.tensor_count, &meta)?;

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

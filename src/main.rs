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
    let _ = (offsets, &table);
    Ok(())
}

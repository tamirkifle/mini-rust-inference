use std::fmt::Write as _;
use std::io::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use inferrs::bench::{self, Machine, Plan, Report};
use inferrs::compare;
use inferrs::gguf::{self, Cursor, Error, Header, Mapping, Metadata, TensorTable};
use inferrs::model::{Model, Weights};
use inferrs::sampling::Sampler;
use inferrs::session::{peak_rss, Session};
use inferrs::threads;
use inferrs::tokenizer::Tokenizer;

/// Default KV-cache capacity. `Model::new` clamps whatever it is given down to
/// the file's own context length, so an oversized `--max-seq-len` is not an
/// error.
const MAX_SEQ: usize = 2048;

const USAGE: &str = "\
usage: inferrs <model.gguf> --tensors [--offsets]
       inferrs generate <model.gguf> --prompt <text> [-n <tokens>] [--stats]
                        [--temp <t>] [--top-k <k>] [--top-p <p>] [--seed <n>]
                        [--weights q8|f32] [--max-seq-len <n>] [--token-ids]
                        [--dump-logits <path>]
       inferrs bench <model.gguf> [--repeat <n>] [-n <tokens>]
                     [--contexts <n,n,n>] [--weights q8|f32] [--max-seq-len <n>]
                     [--ops]
       inferrs compare <model.gguf> --ref <llama.cpp binary> [-n <tokens>]
                       [--weights q8|f32] [--max-seq-len <n>]";

/// Contexts the sweep visits by default. Short enough to be quick, long enough
/// that the O(context) falloff in attention is visible between the rows.
const BENCH_CONTEXTS: [usize; 3] = [32, 256, 768];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let head = args.first().map(String::as_str);
    let result = match head {
        Some("bench") => bench(&args[1..]),
        Some("compare") => compare(&args[1..]),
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

/// Bulk output, with the two ways a stdout write fails kept apart. A reader
/// that has seen enough closes the pipe, which is what `--tensors | head` does,
/// and that is a finished run, not the panic `println!` raises on EPIPE.
fn emit(text: &str) -> Result<(), String> {
    let mut out = std::io::stdout().lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => std::process::exit(0),
        Err(e) => Err(format!("stdout: {e}")),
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

/// Everything a decode needs, out of a mapping the caller keeps alive: the
/// weights borrow it, so it cannot be created and dropped in here.
fn session<'a>(
    map: &'a Mapping,
    args: &[String],
    max_seq: usize,
    sampler: Sampler,
) -> gguf::Result<Session<'a>> {
    let mut cur = Cursor::new(map);
    let header = Header::parse(&mut cur)?;
    let meta = Metadata::parse(&mut cur, header.metadata_count)?;
    let table = TensorTable::parse(&mut cur, header.tensor_count, &meta)?;
    let tok = Tokenizer::from_metadata(&meta)?;
    let mut weights = Weights::bind(&meta, &table, map)?;
    if flag(args, &["--weights"]) == Some("f32") {
        weights.dequantize();
    }
    Ok(Session::new(Model::new(weights, max_seq), tok, sampler))
}

fn tensors(path: &str, offsets: bool) -> Result<(), String> {
    let (_map, header, meta, table) = open(path).map_err(|e| e.to_string())?;
    let mut out = String::new();
    // Formatting into a String cannot fail; sending it out can, and emit is
    // where that is handled.
    let _ = listing(&mut out, path, &header, &meta, &table, offsets);
    emit(&out)
}

fn listing(
    out: &mut String,
    path: &str,
    header: &Header,
    meta: &Metadata,
    table: &TensorTable,
    offsets: bool,
) -> std::fmt::Result {
    writeln!(out, "GGUF File: {path}")?;
    writeln!(out, "  Version: {}", header.version)?;
    if let Some(arch) = meta.str("general.architecture") {
        writeln!(out, "  Architecture: {arch}")?;
    }
    if let Some(name) = meta.str("general.name") {
        writeln!(out, "  Name: {name}")?;
    }
    writeln!(out, "  Tensors: {}", table.len())?;
    writeln!(
        out,
        "  Parameters: {}",
        params(table.iter().map(|t| t.elems()).sum())
    )?;
    writeln!(
        out,
        "  Size: {}",
        size(table.iter().map(|t| t.byte_len()).sum())
    )?;
    let arch = meta.str("general.architecture").unwrap_or("llama");
    writeln!(
        out,
        "  Layers: {}",
        meta.u32(&format!("{arch}.block_count")).unwrap_or(0)
    )?;

    writeln!(out, "\nTensors ({} total):", table.len())?;
    writeln!(out, "{:<60} {:>12}  Dtype", "Name", "Shape")?;
    writeln!(out, "{}", "-".repeat(90))?;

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
        writeln!(out, "{:<60} {shape:>12}  {}{off}", t.name, t.dtype.name())?;
    }
    Ok(())
}

/// Decode, and with `--dump-logits` the whole distribution behind every step.
/// That file is the correctness gate: token agreement alone cannot tell a 0.01%
/// logit difference from a wrong kernel.
fn generate(args: &[String]) -> Result<(), String> {
    let path = args.first().filter(|a| !a.starts_with('-'));
    let (Some(path), Some(prompt)) = (path, flag(args, &["--prompt", "-p"])) else {
        return Err("generate wants a model path and --prompt".into());
    };
    let flat = |e: Error| e.to_string();
    let steps =
        number(args, &["-n", "--max-tokens"], 16, "-n wants a token count").map_err(flat)?;
    let max_seq = number(
        args,
        &["--max-seq-len"],
        MAX_SEQ,
        "--max-seq-len wants a length",
    )
    .map_err(flat)?;
    let sampler = sampler(args).map_err(flat)?;

    let named = |e: Error| format!("{path}: {e}");
    let loading = Instant::now();
    let map = Mapping::open(path).map_err(named)?;
    let mut session = session(&map, args, max_seq, sampler).map_err(named)?;
    let load = loading.elapsed();

    let dump_to = flag(args, &["--dump-logits"]);
    let mut dump = String::new();
    let (ids, mut stats) = session.generate(prompt, steps, &mut |next, logits| {
        // One line per step: the token this distribution produced, then the
        // whole distribution. `tests/logits.rs` pins the field count and this
        // exponent format; diffing two dumps needs both to stay put.
        if dump_to.is_some() {
            let _ = write!(dump, "{next}");
            for v in logits {
                let _ = write!(dump, " {v:.7e}");
            }
            dump.push('\n');
        }
    });
    stats.load = load;

    if let Some(to) = dump_to {
        std::fs::write(to, dump).map_err(|e| format!("{to}: {e}"))?;
    }
    if args.iter().any(|a| a == "--token-ids") {
        // One line, space separated, and nothing else on stdout: the gate
        // diffs `tail -1` of two builds.
        let ids: Vec<String> = ids.iter().map(u32::to_string).collect();
        emit(&format!("{}\n", ids.join(" ")))?;
    } else {
        emit(&format!("{}\n", session.tokenizer().decode(&ids)))?;
    }
    // Stats go to stderr so a piped run still gets only the tokens.
    if args.iter().any(|a| a == "--stats") {
        eprintln!("{stats}");
    }
    Ok(())
}

/// Machine, throughput against context, peak RSS. This is the first command
/// most people run, so every failure it can reach is one line of English with
/// the offending path in it rather than a panic.
fn bench(args: &[String]) -> Result<(), String> {
    let Some(path) = args.first().filter(|a| !a.starts_with('-')) else {
        return Err("bench wants a model file: inferrs bench <model.gguf>".into());
    };
    let flat = |e: Error| e.to_string();
    let plan = Plan {
        contexts: contexts(args)?,
        steps: number(args, &["-n", "--max-tokens"], 16, "-n wants a token count").map_err(flat)?,
        repeat: number(args, &["--repeat"], 1, "--repeat wants a pass count")
            .map_err(flat)?
            .max(1),
    };
    let max_seq = number(
        args,
        &["--max-seq-len"],
        MAX_SEQ,
        "--max-seq-len wants a length",
    )
    .map_err(flat)?;

    let named = |e: Error| format!("{path}: {e}");
    let loading = Instant::now();
    let map = Mapping::open(path).map_err(named)?;
    let mut session = session(&map, args, max_seq, Sampler::greedy()).map_err(named)?;
    let load = loading.elapsed();

    // Ahead of the run, so a visitor sees something while the long row is
    // measured, but after the load, so a bad path is the only thing on screen.
    emit(&format!("{}\n\n", Machine::probe()))?;
    let points = bench::measure(&mut session, &plan);
    emit(&format!(
        "{}\n",
        Report {
            model: path.rsplit('/').next().unwrap_or(path).to_string(),
            load,
            threads: threads::decode_threads(),
            steps: plan.steps,
            repeat: plan.repeat,
            points,
            peak_rss: peak_rss(),
            ops: args.iter().any(|a| a == "--ops"),
        }
    ))?;
    Ok(())
}

/// Agreement with llama.cpp on the same model file, same prompts, both greedy.
fn compare(args: &[String]) -> Result<(), String> {
    let Some(path) = args.first().filter(|a| !a.starts_with('-')) else {
        return Err("compare wants a model file and --ref <llama.cpp binary>".into());
    };
    let Some(bin) = flag(args, &["--ref"]) else {
        return Err(format!("{path}: compare wants --ref <llama.cpp binary>"));
    };
    let flat = |e: Error| e.to_string();
    let reference = compare::Reference {
        bin,
        model: path,
        steps: number(args, &["-n", "--max-tokens"], 24, "-n wants a token count").map_err(flat)?,
    };
    let max_seq = number(
        args,
        &["--max-seq-len"],
        MAX_SEQ,
        "--max-seq-len wants a length",
    )
    .map_err(flat)?;
    reference.probe()?;

    let named = |e: Error| format!("{path}: {e}");
    let map = Mapping::open(path).map_err(named)?;
    let mut session = session(&map, args, max_seq, Sampler::greedy()).map_err(named)?;
    let rows = compare::rows(&mut session, &reference);
    // A binary that spawns but completes nothing is as unusable as a missing
    // one, and a table of four identical failures says so worse than one line.
    let failed: Vec<&str> = rows
        .iter()
        .filter_map(|r| r.reference.as_ref().err().map(String::as_str))
        .collect();
    if failed.len() == rows.len() {
        return Err(format!(
            "{bin}: {}",
            failed.first().unwrap_or(&"no prompts")
        ));
    }
    emit(&format!(
        "{}\n",
        compare::Report {
            model: path.rsplit('/').next().unwrap_or(path).to_string(),
            bin,
            steps: reference.steps,
            rows,
        }
    ))?;
    Ok(())
}

fn contexts(args: &[String]) -> Result<Vec<usize>, String> {
    let Some(raw) = flag(args, &["--contexts"]) else {
        return Ok(BENCH_CONTEXTS.to_vec());
    };
    raw.split(',')
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .map_err(|_| format!("--contexts wants token counts like 32,256,768, not {raw:?}"))
        })
        .collect()
}

fn sampler(args: &[String]) -> gguf::Result<Sampler> {
    const WHY: &str = "--temp, --top-k, --top-p and --seed all want numbers";
    Ok(Sampler::new(
        number(args, &["--temp", "-t"], 0.0, WHY)?,
        number(args, &["--top-k"], 0, WHY)?,
        number(args, &["--top-p"], 1.0, WHY)?,
        number(args, &["--seed"], 0, WHY)?,
    ))
}

fn number<T: std::str::FromStr>(
    args: &[String],
    names: &[&str],
    default: T,
    why: &'static str,
) -> gguf::Result<T> {
    match flag(args, names) {
        None => Ok(default),
        Some(v) => v.parse().map_err(|_| Error::BadConfig(why)),
    }
}

/// `names` holds a flag and its aliases, so `-t` and `--temp` cost one entry
/// rather than one branch.
fn flag<'a>(args: &'a [String], names: &[&str]) -> Option<&'a str> {
    let at = args.iter().position(|a| names.contains(&a.as_str()))?;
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

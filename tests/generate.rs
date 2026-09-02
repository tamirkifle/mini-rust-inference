//! The generate loop end to end, through the binary. Skipped when `models/` is
//! absent.

use std::process::Command;

use inferrs::gguf::{Cursor, Header, Mapping, Metadata, TensorTable};
use inferrs::model::Model;
use inferrs::sampling::Sampler;
use inferrs::session::Session;
use inferrs::tokenizer::Tokenizer;

const MODELS: [&str; 2] = [
    "Llama-160M-Chat-v1.Q8_0.gguf",
    "tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
];
const PROMPT: &str = "The capital of France is";

fn path(name: &str) -> Option<String> {
    let p = format!("models/{name}");
    std::path::Path::new(&p).exists().then_some(p)
}

fn run(args: &[&str]) -> (String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_inferrs"))
        .args(args)
        .output()
        .unwrap();
    let err = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "exit {:?}: {err}", out.status.code());
    (String::from_utf8(out.stdout).unwrap(), err)
}

/// The four `--stats` lines, in the order `Stats` prints them.
struct Report {
    prompt: usize,
    prefill_rate: f64,
    decoded: usize,
    decode_rate: f64,
    context: usize,
    rss_mb: f64,
}

fn report(stats: &str) -> Report {
    let field = |line: usize, n: usize| -> String {
        let l = stats.lines().nth(line).unwrap_or_else(|| panic!("{stats}"));
        l.split_whitespace()
            .nth(n)
            .unwrap()
            .trim_matches(['(', 's', 'B', 'M'])
            .to_string()
    };
    Report {
        prompt: field(1, 1).parse().unwrap(),
        prefill_rate: field(1, 5).parse().unwrap(),
        decoded: field(2, 1).parse().unwrap(),
        decode_rate: field(2, 5).parse().unwrap(),
        context: field(2, 9).parse().unwrap(),
        rss_mb: field(3, 2).parse().unwrap(),
    }
}

#[test]
fn forty_tokens_on_every_model() {
    for (i, name) in MODELS.iter().enumerate() {
        // 40 unoptimized decode steps through 1.1B weights take 110s, which is
        // not worth spending on every `cargo test`. Release runs both.
        if i > 0 && cfg!(debug_assertions) {
            continue;
        }
        let Some(model) = path(name) else { continue };
        let (text, stats) = run(&[
            "generate", &model, "--prompt", PROMPT, "-n", "40", "--stats",
        ]);
        let r = report(&stats);
        assert!(!text.trim().is_empty(), "{name}: no output");
        assert_eq!(r.decoded, 40, "{name}: {stats}");
        // The token sampled last is never fed back, so the cache holds one
        // fewer position than the run emitted tokens for.
        assert_eq!(r.context, r.prompt + r.decoded - 1, "{name}: {stats}");
        // A floor here would be a throughput claim, and a debug build sharing
        // ten cores with the other tests in this file reads 0.9 tok/s. What is
        // worth catching is a dead clock: `Stats` reports 0.0 for a zero
        // duration.
        assert!(
            r.prefill_rate > 0.0 && r.decode_rate > 0.0,
            "{name}: {stats}"
        );
        assert!((50.0..4000.0).contains(&r.rss_mb), "{name}: {stats}");
        eprintln!("{name}: {} tok/s at context {}", r.decode_rate, r.context);
    }
}

#[test]
fn a_seed_pins_a_sampled_run() {
    let Some(model) = path(MODELS[0]) else { return };
    let draw = |seed: &str| {
        let args = [
            "generate", &model, "--prompt", PROMPT, "-n", "12", "--temp", "1.0", "--seed", seed,
        ];
        run(&args).0
    };
    assert_eq!(draw("7"), draw("7"));
    assert_ne!(draw("7"), draw("8"));
}

/// A wrong `pos` in the decode loop still produces fluent-looking text, so the
/// session is diffed against a loop written straight against `Model::forward`.
#[test]
fn greedy_decode_matches_a_hand_rolled_loop() {
    let Some(model) = path(MODELS[0]) else { return };
    let map = Mapping::open(&model).unwrap();
    let mut cur = Cursor::new(&map);
    let header = Header::parse(&mut cur).unwrap();
    let meta = Metadata::parse(&mut cur, header.metadata_count).unwrap();
    let table = TensorTable::parse(&mut cur, header.tensor_count, &meta).unwrap();
    let tok = Tokenizer::from_metadata(&meta).unwrap();

    let mut want = Vec::new();
    let mut m = Model::load(&meta, &table, &map, 512).unwrap();
    let ids = tok.encode(PROMPT, true);
    let mut logits = m.forward(&ids, 0).to_vec();
    for step in 0..8 {
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        want.push(best.unwrap() as u32);
        logits = m.forward(&want[step..], ids.len() + step).to_vec();
    }

    let m = Model::load(&meta, &table, &map, 512).unwrap();
    let mut session = Session::new(m, tok, Sampler::greedy());
    let (got, stats) = session.generate(PROMPT, 8, &mut |_, _| {});
    assert_eq!(got, want);
    assert_eq!(stats.prompt_tokens, ids.len());
}

/// Greedy token IDs from `mini-rust-inference`, whose own IDs were checked
/// against llama.cpp. Both engines run Q8_0 weights here, and these two prompts
/// are ones where the two Q8_0 activation roundings do not flip a near-tie, so
/// a diff means the arithmetic moved. `bench/harness/tokdiff.sh` runs the wider
/// suite; see the token-ID section of `bench/FINDINGS.md` for the two prompts
/// that do flip.
const GOLDEN: [(&str, &str, &str); 2] = [
    (
        MODELS[0],
        "Once upon a time, in a small village,",
        "263 767 4257 2259 471 6345 29889 940 471 263 767 1058 10600 297 263 2319",
    ),
    (
        MODELS[1],
        PROMPT,
        "3681 29889 13 13 29906 29889 350 29889 450 7483 310 9556",
    ),
];

#[test]
fn token_ids_match_the_old_engine() {
    for (i, &(name, prompt, want)) in GOLDEN.iter().enumerate() {
        if i > 0 && cfg!(debug_assertions) {
            continue;
        }
        let Some(model) = path(name) else { continue };
        let n = want.split(' ').count().to_string();
        let args = ["generate", &model, "--prompt", prompt, "-n", &n];
        let (ids, _) = run(&[&args[..], &["--token-ids"]].concat());
        assert_eq!(ids.trim(), want, "{name}");
    }
}

/// A cache that runs out mid-decode has to stop, not wrap around and overwrite
/// position zero.
#[test]
fn max_seq_len_caps_the_context() {
    let Some(model) = path(MODELS[0]) else { return };
    let (_, stats) = run(&[
        "generate",
        &model,
        "--prompt",
        PROMPT,
        "-n",
        "64",
        "--max-seq-len",
        "20",
        "--stats",
    ]);
    let r = report(&stats);
    assert_eq!(r.prompt + r.decoded - 1, 20, "{stats}");
    assert_eq!(r.context, 20, "{stats}");
}

/// `-t` and `--max-tokens` are the old CLI's spellings; the harness scripts use
/// both, so an alias that silently falls back to a default is a wrong run that
/// still exits zero.
#[test]
fn short_flags_alias_the_long_ones() {
    let Some(model) = path(MODELS[0]) else { return };
    let draw = |a: &str, b: &str, c: &str, d: &str| {
        run(&[
            "generate",
            &model,
            "--prompt",
            PROMPT,
            a,
            b,
            c,
            d,
            "--seed",
            "3",
            "--token-ids",
        ])
        .0
    };
    let long = draw("--max-tokens", "6", "--temp", "0.9");
    assert_eq!(long, draw("-n", "6", "-t", "0.9"));
    assert_ne!(long, draw("-n", "6", "-t", "0.0"));
}

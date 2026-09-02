//! `inferrs compare`: run llama.cpp over the same prompts, greedily, and say
//! where the two engines part company.
//!
//! llama.cpp's CLI will hand over the prompt's token ids and the generated
//! text. It will not hand over generated token ids or logits in any form that
//! survives a release, so the token half of this compares the tokenizer and the
//! text half compares everything downstream of it.

use std::process::Command;

/// Enough shapes to catch a wrong tokenizer — numerals, a comma-heavy opener,
/// a question — and short enough that four reference runs stay under a minute.
pub const PROMPTS: [&str; 4] = [
    "The capital of France is",
    "Once upon a time, in a small village,",
    "Question: What is 2 + 2? Answer:",
    "The three primary colors are red,",
];

pub struct Reference<'a> {
    pub bin: &'a str,
    pub model: &'a str,
    pub steps: usize,
}

pub struct RefRun {
    /// The prompt's ids. Empty if the reference stopped logging them.
    pub tokens: Vec<u32>,
    pub text: String,
}

impl Reference<'_> {
    /// Costs one process spawn to learn that `--ref` is wrong, which beats
    /// learning it after a 1.1 GB model has been paged in.
    pub fn probe(&self) -> Result<(), String> {
        Command::new(self.bin)
            .arg("--version")
            .output()
            .map(|_| ())
            .map_err(|e| format!("--ref {}: {e}", self.bin))
    }

    pub fn run(&self, prompt: &str) -> Result<RefRun, String> {
        let steps = self.steps.to_string();
        // -ngl 0 is the load-bearing flag: llama.cpp offloads to Metal or CUDA
        // by default, and then the comparison is against arithmetic this engine
        // never claimed to match.
        let out = Command::new(self.bin)
            .args(["-m", self.model, "-p", prompt, "-n", &steps])
            .args(["--temp", "0", "--top-k", "1", "--seed", "1"])
            .args(["-ngl", "0", "-no-cnv", "--no-warmup", "--verbose-prompt"])
            .output()
            .map_err(|e| format!("{}: {e}", self.bin))?;

        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() {
            let last = stderr.lines().rev().find(|l| !l.trim().is_empty());
            return Err(format!("{}: {}", out.status, last.unwrap_or("no output")));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let text = continuation(&stdout, prompt)
            .ok_or("did not echo the prompt back on stdout".to_string())?;
        Ok(RefRun {
            tokens: prompt_tokens(&stderr),
            text,
        })
    }
}

/// llama.cpp writes the prompt back before the continuation, rendered by its
/// detokenizer, so SentencePiece gives it a leading space nobody typed.
/// `[end of text]` is appended when generation stops on EOS; this engine stops
/// there silently.
fn continuation(stdout: &str, prompt: &str) -> Option<String> {
    let tail = stdout.trim_start().strip_prefix(prompt.trim())?;
    Some(
        tail.trim_end()
            .trim_end_matches("[end of text]")
            .trim_end()
            .to_string(),
    )
}

/// `--verbose-prompt` lists the prompt one token per line, as `450 -> ' The'`.
fn prompt_tokens(stderr: &str) -> Vec<u32> {
    stderr
        .lines()
        .filter_map(|l| l.split_once(" -> ")?.0.trim().parse().ok())
        .collect()
}

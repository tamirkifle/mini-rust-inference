//! `inferrs compare`: run llama.cpp over the same prompts, greedily, and say
//! where the two engines part company.
//!
//! llama.cpp's CLI will hand over the prompt's token ids and the generated
//! text. It will not hand over generated token ids or logits in any form that
//! survives a release, so the token half of this compares the tokenizer and the
//! text half compares everything downstream of it.

use std::fmt;
use std::process::Command;

use crate::session::Session;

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

/// One prompt through both engines. `reference` carries the failure when the
/// reference could not be run or its output could not be read.
pub struct Row {
    pub prompt: &'static str,
    pub tokens: Vec<u32>,
    pub text: String,
    /// Per decode step: the top-2 logit gap, and how many characters of `text`
    /// exist once that step's token is appended.
    pub margins: Vec<(f32, usize)>,
    pub reference: Result<RefRun, String>,
}

impl Row {
    /// The step a character index lands in, with the margin this engine had
    /// there. A greedy flip under a margin near zero is the two engines
    /// rounding Q8_0 differently; one under a wide margin is a bug.
    fn margin_at(&self, at: usize) -> Option<(usize, f32)> {
        let step = self.margins.iter().position(|&(_, end)| end > at)?;
        Some((step, self.margins[step].0))
    }

    /// Character index of the first disagreement, counting a shorter
    /// continuation as a disagreement at its own end.
    fn diverges_at(&self, other: &str) -> Option<usize> {
        let (engine, reference) = (self.text.chars(), other.chars());
        engine
            .clone()
            .zip(reference)
            .position(|(a, b)| a != b)
            .or_else(|| {
                let n = engine.count().min(other.chars().count());
                (self.text.chars().count() != other.chars().count()).then_some(n)
            })
    }
}

/// The continuation from `at` on, one line, capped so a wrapped terminal does
/// not hide which side is which.
fn snippet(text: &str, at: usize) -> String {
    text.chars()
        .skip(at)
        .take(44)
        .flat_map(|c| match c {
            '\n' => "\\n".chars().collect::<Vec<_>>(),
            '\t' => "\\t".chars().collect(),
            c => vec![c],
        })
        .collect()
}

pub struct Report<'a> {
    pub model: String,
    pub bin: &'a str,
    pub steps: usize,
    pub rows: Vec<Row>,
}

impl fmt::Display for Report<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "compare  {}", self.model)?;
        writeln!(f, "  reference  {}", self.bin)?;
        writeln!(
            f,
            "  steps      {} per prompt, greedy, CPU only\n",
            self.steps
        )?;
        writeln!(f, "  {:<41}{:<14}continuation", "prompt", "prompt tokens")?;

        let (mut tokens_ok, mut text_ok, mut ran) = (0, 0, 0);
        let mut diverged = Vec::new();
        for row in &self.rows {
            let (a, b) = match &row.reference {
                Err(why) => ("-".to_string(), format!("reference failed: {why}")),
                Ok(r) => {
                    ran += 1;
                    tokens_ok += usize::from(r.tokens == row.tokens);
                    let at = row.diverges_at(&r.text);
                    text_ok += usize::from(at.is_none());
                    if let Some(at) = at {
                        diverged.push((row, r, at));
                    }
                    (tokens(&row.tokens, &r.tokens), text(&row.text, at))
                }
            };
            writeln!(f, "  {:<41}{a:<14}{b}", format!("{:?}", row.prompt))?;
        }

        for (row, r, at) in diverged {
            writeln!(f, "\n  {:?} from char {at}", row.prompt)?;
            if let Some((step, gap)) = row.margin_at(at) {
                writeln!(
                    f,
                    "    step {step}, inferrs top-2 logit gap there was {gap:.4}"
                )?;
            }
            writeln!(f, "    reference  {}", snippet(&r.text, at))?;
            writeln!(f, "    inferrs    {}", snippet(&row.text, at))?;
        }
        write!(
            f,
            "\n{tokens_ok}/{ran} prompts tokenize identically, \
             {text_ok}/{ran} continuations agree"
        )
    }
}

fn tokens(ours: &[u32], theirs: &[u32]) -> String {
    if theirs.is_empty() {
        "not reported".into()
    } else if ours == theirs {
        format!("{}/{}", ours.len(), theirs.len())
    } else {
        format!("differ, {} vs {}", ours.len(), theirs.len())
    }
}

fn text(ours: &str, at: Option<usize>) -> String {
    match at {
        None => format!("identical, {} chars", ours.chars().count()),
        Some(at) => format!("diverges at char {at}"),
    }
}

/// Distance from the greedy pick to the runner-up, in logits.
fn top2_gap(logits: &[f32]) -> f32 {
    let (mut best, mut next) = (f32::MIN, f32::MIN);
    for &v in logits {
        if v > best {
            next = best;
            best = v;
        } else if v > next {
            next = v;
        }
    }
    best - next
}

/// One session serves every prompt: `generate` prefills from position zero, so
/// nothing carries over between them.
pub fn rows(session: &mut Session, r: &Reference) -> Vec<Row> {
    PROMPTS
        .iter()
        .map(|&prompt| {
            let mut gaps = Vec::new();
            let (ids, _) = session.generate(prompt, r.steps, &mut |_, logits| {
                gaps.push(top2_gap(logits))
            });
            let tok = session.tokenizer();
            let margins = gaps
                .iter()
                .zip(1..=ids.len())
                .map(|(&gap, n)| (gap, tok.decode(&ids[..n]).chars().count()))
                .collect();
            Row {
                prompt,
                tokens: tok.encode(prompt, true),
                text: tok.decode(&ids).trim_end().to_string(),
                margins,
                reference: r.run(prompt),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Trimmed from a real `llama-completion --verbose-prompt` run against
    /// Llama-160M. The sampler-chain line is in the fixture on purpose: it
    /// carries ` -> ` too, and a parser that only splits on the arrow keeps it.
    const STDERR: &str = "\
main: number of tokens in prompt = 11
     1 -> '<s>'
  9038 -> ' Once'
  2501 -> ' upon'
   263 -> ' a'
   931 -> ' time'
 29892 -> ','
   297 -> ' in'
   263 -> ' a'
  2319 -> ' small'
  5720 -> ' village'
 29892 -> ','

sampler chain: logits -> ?penalties -> top-k -> top-p -> temp-ext -> dist
";

    #[test]
    fn prompt_ids_come_off_the_verbose_log() {
        let ids = prompt_tokens(STDERR);
        assert_eq!(
            ids,
            [1, 9038, 2501, 263, 931, 29892, 297, 263, 2319, 5720, 29892]
        );
    }

    #[test]
    fn the_echoed_prompt_and_the_eos_marker_come_off_the_front_and_back() {
        let out = " Once upon a time, in a small village, a man named John. [end of text]\n";
        let got = continuation(out, "Once upon a time, in a small village,");
        assert_eq!(got.as_deref(), Some(" a man named John."));
    }

    /// A reference that answers something other than a completion has to be
    /// rejected, not silently compared against the whole of its stdout.
    #[test]
    fn output_that_never_echoes_the_prompt_is_not_a_continuation() {
        assert_eq!(
            continuation("usage: llama-cli [options]\n", "The capital"),
            None
        );
    }

    fn row(text: &str, margins: &[(f32, usize)]) -> Row {
        Row {
            prompt: "p",
            tokens: vec![],
            text: text.into(),
            margins: margins.to_vec(),
            reference: Err(String::new()),
        }
    }

    #[test]
    fn divergence_is_a_character_index_and_a_short_tail_counts() {
        assert_eq!(row("abcdef", &[]).diverges_at("abcXef"), Some(3));
        assert_eq!(row("abcdef", &[]).diverges_at("abcdef"), None);
        assert_eq!(row("abcdef", &[]).diverges_at("abcd"), Some(4));
        // Multibyte: the index has to be in characters, or the snippet that
        // prints from it slices mid-codepoint.
        assert_eq!(row("héllo", &[]).diverges_at("héllX"), Some(4));
    }

    /// The margin that explains a flip is the one from the step whose token
    /// contains the diverging character, not the step before or after it.
    #[test]
    fn a_character_index_maps_back_to_the_step_that_wrote_it() {
        let r = row("abcdefgh", &[(1.0, 2), (0.5, 5), (9.0, 8)]);
        assert_eq!(r.margin_at(0), Some((0, 1.0)));
        assert_eq!(r.margin_at(2), Some((1, 0.5)));
        assert_eq!(r.margin_at(4), Some((1, 0.5)));
        assert_eq!(r.margin_at(7), Some((2, 9.0)));
        assert_eq!(r.margin_at(8), None);
    }

    #[test]
    fn top_two_gap_finds_the_runner_up_wherever_it_sits() {
        assert_eq!(top2_gap(&[1.0, 5.0, 4.0, 2.0]), 1.0);
        assert_eq!(top2_gap(&[5.0, 4.0]), 1.0);
        assert_eq!(top2_gap(&[4.0, 5.0]), 1.0);
        assert_eq!(top2_gap(&[3.0, 3.0]), 0.0);
    }
}

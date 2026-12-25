use std::time::{Duration, Instant};

/// The parts of a forward pass worth telling apart. Everything that is neither
/// a matmul nor attention (embedding row, norms, rope, swiglu, residual adds)
/// is one bucket, because together it is a small one.
#[derive(Clone, Copy)]
pub enum Op {
    Qkv,
    Attention,
    AttnOut,
    GateUp,
    Down,
    LmHead,
    Rest,
}

impl Op {
    pub const NAMES: [&'static str; 7] = [
        "q, k, v",
        "attention",
        "attn out",
        "gate, up",
        "down",
        "lm_head",
        "the rest",
    ];
}

/// Wall time per kind of op, charged to whichever op ran since the last lap.
/// Always on: a lap is one clock read, and TinyLlama takes 200 of them for a
/// token that lasts tens of milliseconds.
#[derive(Clone, Copy)]
pub struct OpClock {
    last: Instant,
    pub spent: [Duration; Op::NAMES.len()],
}

impl Default for OpClock {
    fn default() -> Self {
        Self {
            last: Instant::now(),
            spent: Default::default(),
        }
    }
}

impl OpClock {
    /// Time between two forward passes belongs to neither.
    pub fn start(&mut self) {
        self.last = Instant::now();
    }

    pub fn lap(&mut self, op: Op) {
        let now = Instant::now();
        self.spent[op as usize] += now - self.last;
        self.last = now;
    }
}

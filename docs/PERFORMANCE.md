# Performance findings

What came out of measuring this engine rather than designing it. The headline tables live in
the README; what follows is where the time went, what changed it, and what did not.

Unless a section says otherwise, the machine is one laptop: MacBookPro18,3, M1 Pro, 8
performance cores plus 2 efficiency, 16 GiB, macOS 15.7.1, aarch64. Figures are medians of
three separate invocations, and comparisons alternate the two builds. "Before" is the tag
`baseline-v0`, which ran its kernels on rayon.
[`LIMITATIONS.md`](LIMITATIONS.md) says what these numbers do not establish.

## What a token spends

At batch 1 a decode step reads every weight once: 146 MB for Llama-160M and 1.10 GB for
TinyLlama. This chip reads 110 to 113 GB/s with 8 threads
([`cargo bench --bench stream`](../benches/stream.rs)). `inferrs bench --ops` splits a token by
the kind of work, in ms at 8 threads, 75% to 86% idle:

| op | 160M ctx 95 | | 160M ctx 799 | | TinyLlama ctx 95 | |
|---|---:|---:|---:|---:|---:|---:|
| | before | after | before | after | before | after |
| q, k, v | 1.33 | 0.28 | 1.33 | 0.30 | 3.69 | 1.47 |
| attention | 0.75 | 0.12 | 3.12 | 0.54 | 1.39 | 0.34 |
| attention out | 0.46 | 0.12 | 0.47 | 0.14 | 1.49 | 1.20 |
| gate, up | 1.68 | 0.60 | 1.73 | 0.62 | 7.01 | 5.23 |
| down | 0.95 | 0.38 | 0.84 | 0.39 | 4.46 | 3.16 |
| lm_head | 0.31 | 0.25 | 0.31 | 0.25 | 0.77 | 0.66 |
| the rest | 0.13 | 0.11 | 0.13 | 0.11 | 0.45 | 0.42 |
| **sum** | **5.57** | **1.85** | **8.04** | **2.34** | **19.26** | **12.39** |

Before, the 160M read its weights at about 26 GB/s, a quarter of what the memory gives. So it was not waiting
for memory. After, it is at 79 GB/s and TinyLlama at 89.

![Roofline of the M1 Pro: gate and up on both models, and attention, before and after](roofline.svg)

The figure is drawn by [`tools/roofline.py`](../tools/roofline.py) from those two commands. The two horizontal lines are
eight times what one thread does with its weight in L1. No kernel can be above both a line and the slope.

## Handing out the work cost more than some of the work

A decode step is dozens of matmuls of 20 to 400 µs, and each is split over all threads and joined
again. From outside its pool, rayon took 36 to 44 µs a split at 6 threads and 65 to 71 µs at 8, because sleeping
workers have to be woken. The 160M made 49 splits per token, and 48 of its 85 matmuls were below the
size limit for splitting and ran on one thread.

[`src/threads.rs`](../src/threads.rs) keeps its workers polling one counter between kernels, and parks them
after 2^15 polls. A split costs 4.0 µs at 6 threads and 6.4 at 8. At that price three more things pay:

| change | 160M decode, 8 threads | 160M prefill, 768 tokens |
|---|---:|---:|
| split every matmul above 2^17 multiply-adds, not 2^20 | 1.95x | |
| q, k and v share one split, and so do gate and up | 1.14x | |
| a thread takes whole prompt rows of a matmul | 1.00x | 1.33x |

The price is CPU time: the workers burn their cores while a token is decoded, also when they
have nothing to do.

## Ten threads lose to eight

The default is one thread per performance core. With 10 threads the same build decodes the 160M at
101.1 tok/s at context 815, and with 8 at 190.4. (Those two are from before attention changed.)

The two efficiency cores need 1.36x as long for a piece of work, which does not explain a factor
of two, and cutting the work into 4 or 16 pieces per thread did not bring it back. Involuntary context
switches do explain it. A 400-token decode has 6,000 to 9,000 of them at 8 threads and 47,000 to 72,000
at 10. With a spinning thread on every core, whatever else the system runs has to push one out, and
a split is not done until that thread is back.

`INFERRS_THREADS` sets another width, and `--stats` prints the one it used:

```bash
INFERRS_THREADS=4 inferrs generate models/Llama-160M-Chat-v1.Q8_0.gguf \
    --prompt 'The capital of France is' -n 60 --stats
```

## Attention read one head at a time from a cache stored by position

The KV cache kept all heads of a position side by side. On the 160M, a head then reads 256 bytes out of
every 3 KB and skips the other heads' bytes. Storing each head's
rows together is a change of index arithmetic and keeps every bit of the output. In ms of attention per
token, 8 threads, context about 800:

| model | by position | by head | and 8 accumulators | and half precision |
|---|---:|---:|---:|---:|
| Llama-160M | 2.99 | 0.86 | 0.74 | 0.52 |
| TinyLlama-1.1B | 3.39 | 2.59 | 1.49 | 1.68 |

Half precision did not make TinyLlama faster: 1.63 and 1.68 ms in the same run, inside the noise. Eight query heads share
each of its KV heads, so most reads come from L2 already. It halves the cache, 92 to 46 MB at 2048 positions, and
that is why it stayed.

The last two columns change the arithmetic. With f32 weights the logits move by 1.0e-6 and 4.6e-4
relative L2. Q8_0 weights sit 2e-2 to 3e-2 from f32 ones, before and after.

## At batch 1 the weight bytes are the work

At the decode shape the Q8_0 kernel moves 103 GB/s of weight blocks and the f32 one 115 GB/s, both close to
what the memory gives. Q8_0 still finishes in 0.46 ms against 1.56, because a block is 34 bytes per 32
values against f32's 128. It reads about a quarter of the bytes.

So keeping the weights quantized pays twice. It was adopted to fit a 1.1B model in memory on
a 16 GiB machine, and the decode rate comes with it.

## The f32 kernel was waiting on an adder

[`cargo bench --bench kernels`](../benches/kernels.rs) times a one-accumulator dot product, the engine's eight-accumulator
one, and the Q8_0 kernel, on 1 thread and on 8. The decode shape is `[1, 4096]` against an `[11008, 4096]`
weight. Median of three release invocations, each the median of nine repetitions, 79% to 86% idle:

| kernel | threads | accumulators | decode shape | range |
|---|---:|---:|---:|---:|
| naive | 1 | 1 | 41.49 ms | 41.47–41.66 |
| f32 | 1 | 8 | 5.43 ms | 5.42–5.48 |
| naive | 8 | 1 | 5.48 ms | 5.48–6.07 |
| f32 | 8 | 8 | 1.56 ms | 1.56–1.57 |
| Q8_0 read in place | 1 | | 2.31 ms | 2.29–2.32 |
| Q8_0 read in place | 8 | | 0.46 ms | 0.46–0.47 |

f32 addition is not associative, so a `sum()` over a dot product compiles to one dependency
chain of `fadd`s, and LLVM is not allowed to split it. It vectorized the multiplies anyway
and then unpacked them: `fmul.4s` followed by sixteen dependent scalar `fadd`s. The f32 kernel
keeps eight accumulators so the compiler can split the reduction.

From the first row to the fourth is 26.6x, and the accumulators are 7.6x of it, measured on
one thread. Threads give the rest, and how much they give depends on the kernel: 7.6x on
the one-accumulator loop, 3.5x on the other. The serial loop reads its weight at 4.3 GB/s
and is waiting on its adder, so each added core brings its own adder. The f32 kernel on one thread
already reads 33 GB/s, and eight threads reach 115, where the memory has no more to give.

An earlier version of this page credited the accumulators with the whole ratio, from a ladder whose second
rung changed the thread count and the accumulator count at once.

The f32 kernel is plain Rust, and `fmla` stays out of reach for it: contracting `a * b + c` would change the
rounding, and Rust does not allow it without `f32::mul_add`.

## What a hand-written kernel adds to the compiler's

LLVM already found `sdot` for the Q8_0 dot product. The disassembly of the linked binary shows where the
rest of the time went: 40 instructions per block of 32 weights, and 26 of them convert the block's one
half-precision scale to f32 in software.

```asm
; before, one block of one row: 40 instructions
ldurb  w30, [x27, #-0x2]      ; 26 like this for the scale:
ldurb  w4,  [x27, #-0x1]      ;   exponent, subnormals, infinities, sign
...
fmov   s1, w11
ldp    q2, q3, [x27]
ldp    q4, q5, [x28, #-0x20]
sdot.4s v6, v5, v3
sdot.4s v6, v4, v2
addv.4s s2, v6
scvtf  s2, s2
fmul   s1, s3, s1
fmul   s1, s1, s2
fadd   s0, s0, s1

; after, one block of each of four rows: 45 instructions
sdot.4s v4, v3, v1            ; eight of these
...
addp.4s v4, v4, v6            ; three of these, for four sums
addp.4s v1, v6, v7
addp.4s v1, v4, v1
fcvtl  v2.4s, v3.4h           ; four scales at once
fmul.4s v2, v2, v3[0]
scvtf.4s v1, v1
fmul.4s v1, v2, v1
fadd.4s v0, v0, v1
```

[`src/ops/q8_neon.rs`](../src/ops/q8_neon.rs) does the same sums in the same order, so token IDs are identical to the scalar
kernel's. Per token at context 79:

| model | threads | compiler | by hand | |
|---|---:|---:|---:|---:|
| Llama-160M | 1 | 8.47 ms | 3.88 ms | 2.18x |
| Llama-160M | 8 | 1.89 ms | 1.73 ms | 1.09x |
| TinyLlama-1.1B | 1 | 60.8 ms | 34.3 ms | 1.77x |
| TinyLlama-1.1B | 8 | 11.97 ms | 12.32 ms | no gain |

One thread is limited by instructions and eight by memory. Software prefetch made one thread
4% to 113% slower here and gave eight threads nothing, so the NEON kernel has none.

## Two x86 servers

One evening on two nodes of a university cluster: two sockets of Xeon Gold 6448Y (Sapphire Rapids, 64
cores, 128 hyperthreads, 2 NUMA nodes) and two sockets of EPYC 7702 (Zen 2, 128 cores, 8 NUMA nodes), 64 cores of
which were ours. The laptop's numbers elsewhere on this page do not depend on them.

[`src/ops/q8_x86.rs`](../src/ops/q8_x86.rs) is the four-row kernel in AVX2, and in AVX-512 VNNI on 256-bit registers where the
CPU has it. The choice is made at run time. On both machines 16 of 16 token streams are identical to the scalar build's. One
token at context 79, weights on the first NUMA node, median of three:

| CPU | model | threads | scalar | four rows | and prefetch | |
|---|---|---:|---:|---:|---:|---:|
| Sapphire Rapids, VNNI | Llama-160M | 1 | 20.00 ms | 11.89 ms | 8.73 ms | 2.29x |
| | Llama-160M | 16 | 2.41 ms | 1.87 ms | 1.70 ms | 1.42x |
| | TinyLlama-1.1B | 1 | 147.6 ms | 74.5 ms | 59.7 ms | 2.47x |
| | TinyLlama-1.1B | 16 | 14.76 ms | 9.60 ms | 8.74 ms | 1.69x |
| Zen 2, AVX2 | Llama-160M | 1 | 20.40 ms | 21.54 ms | 15.50 ms | 1.32x |
| | Llama-160M | 16 | 5.99 ms | 4.85 ms | 5.21 ms | 1.15x |
| | TinyLlama-1.1B | 1 | 149.0 ms | 100.1 ms | 80.2 ms | 1.86x |
| | TinyLlama-1.1B | 16 | 44.24 ms | 37.57 ms | 36.55 ms | 1.21x |

Four rows at once is not free on x86. On one Zen 2 core it made the 160M slower: its rows are 816 bytes, and four short
streams that start and stop are harder for the hardware prefetcher to follow than one long one. A kernel that walked a single
row, four blocks at a time, took 14.2 ms there, which fits that reading, but it lost to four rows on TinyLlama, whose rows are
longer. Asking for the same block of the next four rows works on both. The hint that lost on the M1 wins here.

The hardware counters on Sapphire Rapids say the same, for 64 tokens of TinyLlama on one thread:

| kernel | instructions | cycles | per cycle | last-level misses |
|---|---:|---:|---:|---:|
| scalar | 132.5 G | 33.2 G | 3.99 | 267 M |
| four rows | 27.7 G | 19.2 G | 1.44 | 459 M |
| and prefetch | 29.9 G | 14.3 G | 2.09 | 480 M |

The scalar loop looks healthy at four instructions per cycle and is the slowest of the three. The SIMD kernel needs 4.8x fewer
instructions, and then waits for memory.

**More threads than 16.** Decode tok/s at context 127, weights spread over all NUMA nodes:

| threads | 1 | 4 | 8 | 16 | 24 | 32 | 48 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sapphire Rapids, 160M | 100 | 330 | 529 | 671 | 662 | 626 | 514 | 430 | 303 |
| Sapphire Rapids, TinyLlama | 15.1 | 52.5 | 90.9 | 138.5 | 153.9 | 153.6 | 152.0 | 134.2 | 104.0 |
| Zen 2, 160M | 42.0 | 143 | 232 | 335 | 320 | 335 | 320 | 338 | |
| Zen 2, TinyLlama | 8.9 | 26.5 | 34.0 | 35.2 | 34.3 | 32.8 | 35.3 | 32.8 | |

The default stops at 16 threads. That is within 10% of the best width in each row, and a good deal better than one thread per CPU.
Prefill still gains up to 32 threads (1,664 to 1,809 tok/s on the 160M on Sapphire Rapids) and falls by more than half at 48.

**Where the weights are.** A mapped file's pages stay on the NUMA node of whoever read the file first. `numactl` on
the program alone does not move them. Decode tok/s:

| CPU | threads | model | same node | spread | other socket |
|---|---|---|---:|---:|---:|
| Sapphire Rapids | 8, on node 0 | Llama-160M | 536 | 513 | 485 |
| | | TinyLlama-1.1B | 97.9 | 93.0 | 73.2 |
| | 32, anywhere | TinyLlama-1.1B | 125 | 154 | |
| Zen 2 | 16, on node 0 | Llama-160M | 221 | 163 | 78 |
| | | TinyLlama-1.1B | 29.4 | 23.9 | 17.4 |
| | 32, anywhere | Llama-160M | 191 | 337 | |
| | | TinyLlama-1.1B | 28.5 | 35.5 | |

The engine does nothing about this. On such a machine, read the file into memory with
`numactl --interleave=all cat model.gguf > /dev/null` before the first run, or keep threads and file on one node.

**Not explained.** TinyLlama on Zen 2 stops at 39 GB/s of weights from 8 threads up, with the weights spread, where a plain read of
spread memory gets 85 to 185 GB/s at 16. A file's pages are 4 KB there and the read used huge ones, but the read is no slower with
huge pages turned off.

## The load that does not load

`load 0.01s` is the time to map the file. The reading happens in the first forward pass, one page fault for
each 16 KB of weights. Load plus time to first token on a 6-token prompt, median of five:

| model | file | time | minor faults | major faults |
|---|---|---:|---:|---:|
| Llama-160M | on disk | 86 ms | 564 | 8,977 |
| Llama-160M | in the page cache | 14 ms | 9,245 | 0 |
| TinyLlama-1.1B | on disk | 419 ms | 237 | 67,046 |
| TinyLlama-1.1B | in the page cache | 72 ms | 67,250 | 0 |

`madvise(MADV_WILLNEED)` on the mapping lost in three of the four cases (78, 18, 494 and 99 ms), because on macOS the
call returns only when the file has been read. It is not in the engine. `--stats` prints the faults.

## llama.cpp on the same files

llama.cpp build 8240 (`d088d5b74`) from homebrew with `-dev none -ngl 0`, so no GPU, against this engine on
the same GGUF files. Decode tok/s after a prompt of 32, 256 and 768 tokens, three alternating invocations, 79% to 87% idle:

| model | threads | inferrs | llama.cpp |
|---|---:|---|---|
| Llama-160M | 6 | 510.7 / 478.4 / 427.5 | 426.3 / 365.2 / 290.3 |
| Llama-160M | 8 | 504.1 / 485.1 / 382.0 | 410.9 / 335.4 / 285.7 |
| TinyLlama-1.1B | 6 | 79.6 / 76.3 / 69.4 | 77.4 / 69.2 / 58.8 |
| TinyLlama-1.1B | 8 | 80.4 / 76.6 / 73.3 | 72.6 / 64.8 / 56.8 |

At the tag `baseline-v0` llama.cpp was ahead by 1.25x to 2.42x in the same table. This is one build, with default options, on one
laptop, and it says nothing about other models, quantizations or hardware.

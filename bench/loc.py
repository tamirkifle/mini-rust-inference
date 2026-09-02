#!/usr/bin/env python3
"""Real code vs tests vs comments, per area, against the budget in CLAUDE.md.

Real code means non-blank, non-comment, outside `#[cfg(test)]`. That last part is
what makes the number honest: the old repo's src/ was 35,290 lines, but 41% of it
was inline test modules and 21% was doc comments.
"""
import re
import subprocess
import sys

BUDGET = {
    "gguf": 750,
    "ops": 500,
    "model": 400,
    "attention": 300,
    "tensor": 250,
    "tokenizer": 200,
    "sampling": 120,
}
TOTAL_BUDGET = 2970


def split(path):
    code = tests = comments = 0
    in_test = False
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        if re.match(r"#\[cfg\(test\)\]", s):
            in_test = True
        if in_test:
            tests += 1
        elif not s:
            pass
        elif s.startswith("//"):
            comments += 1
        else:
            code += 1
    return code, tests, comments


def area(path):
    parts = path.split("/")
    return parts[1] if len(parts) > 2 else parts[-1].removesuffix(".rs")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    files = subprocess.check_output(
        ["git", "-C", root, "ls-files", "src"], text=True
    ).split()
    if not files:
        print("no tracked files under src/")
        return 0

    per = {}
    for f in files:
        c, t, m = split(f"{root}/{f}")
        a = per.setdefault(area(f), [0, 0, 0])
        a[0] += c
        a[1] += t
        a[2] += m

    code = sum(v[0] for v in per.values())
    tests = sum(v[1] for v in per.values())
    comments = sum(v[2] for v in per.values())

    print(f"{'area':<14}{'code':>7}{'budget':>8}{'':>3}{'tests':>7}{'comments':>10}")
    over = []
    for name, (c, t, m) in sorted(per.items(), key=lambda kv: -kv[1][0]):
        b = BUDGET.get(name)
        flag = ""
        if b:
            flag = "OVER" if c > b else ""
            if flag:
                over.append((name, c, b))
        print(f"{name:<14}{c:7d}{(b or ''):>8}{flag:>5}{t:7d}{m:10d}")

    print(f"\n{'total':<14}{code:7d}{TOTAL_BUDGET:8d}")
    if code:
        print(f"comments/code  {comments / code:.2f}   (target ~0.07, old repo was 0.68)")
        print(f"tests/code     {tests / code:.2f}   (old repo was 1.32)")
    if code > TOTAL_BUDGET:
        print(f"\nover total budget by {code - TOTAL_BUDGET} lines")
    for name, c, b in over:
        print(f"over budget: {name} at {c}, budget {b}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

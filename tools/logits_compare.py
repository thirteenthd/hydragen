#!/usr/bin/env python3
# M1-G2 parity comparator for LOGS dumps (both engines write the same record:
# {int32 magic 'LOGS', int32 T, int32 n_vocab, int32 rec}, int64 pos0, T*n_vocab float32 rows;
# row i is the logits at position pos0+i).  Indexes position -> row (LAST write wins: a
# speculative round verifies a proposal row at position p conditioned on the draft prefix, and a
# later round re-verifies p with the accepted chain; the LAST write is the row whose conditioning
# is the greedy chain, which is what a sequential decode reproduces), then reports max|dlogit|
# and greedy agreement over the common positions.
import struct, sys

def load(path):
    rows = {}
    with open(path, "rb") as f:
        while True:
            hdr = f.read(16)
            if len(hdr) < 16: break
            magic, T, nv, rec = struct.unpack("<iiii", hdr)
            if magic != 0x53474F4C:
                sys.exit(f"{path}: bad magic {magic:#x} at record {len(rows)}")
            (pos0,) = struct.unpack("<q", f.read(8))
            for i in range(T):
                buf = f.read(nv * 4)
                if len(buf) < nv * 4:
                    sys.exit(f"{path}: truncated row at pos {pos0+i}")
                    # noqa
                import array
                a = array.array("f")
                a.frombytes(buf)
                p = pos0 + i
                rows[p] = a   # last write wins (the greedy-chain re-verification of p is the last one)
    return rows

def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    per_pos = "--per-position" in sys.argv[3:]
    A, B = load(a_path), load(b_path)
    common = sorted(set(A) & set(B))
    if not common:
        sys.exit("no common positions")
    n_vocab = len(A[common[0]])
    maxd, maxpos, argmax_pos, argmax_tok, mism = 0.0, None, None, None, 0
    nan_rows = 0
    for p in common:
        ra, rb = A[p], B[p]
        ga = max(range(n_vocab), key=lambda v: ra[v])
        gb = max(range(n_vocab), key=lambda v: rb[v])
        if ga != gb:
            mism += 1
            if argmax_pos is None:
                argmax_pos, argmax_tok = p, (ga, gb)
        pd = 0.0
        for v in range(n_vocab):
            x, y = ra[v], rb[v]
            if x != x or y != y:
                nan_rows += 1
                continue
            d = abs(x - y)
            if d > maxd:
                maxd, maxpos = d, p
            if d > pd:
                pd = d
        if per_pos:
            print(f"  position {p}: max|d| = {pd:.6g}  argmax A={ga} B={gb}")
    print(f"A={a_path} records={len(A)}  B={b_path} records={len(B)}  common={len(common)} n_vocab={n_vocab}")
    print(f"max|dlogit| = {maxd:.6g} (position {maxpos})")
    print(f"greedy mismatches = {mism} / {len(common)}  agreement = {100.0*(len(common)-mism)/len(common):.2f}%")
    if argmax_pos is not None:
        print(f"first argmax divergence at position {argmax_pos}: A={argmax_tok[0]} B={argmax_tok[1]}")
    print(f"NaN rows = {nan_rows}")
    only_a, only_b = len(set(A) - set(B)), len(set(B) - set(A))
    print(f"positions only in A = {only_a}, only in B = {only_b}")

if __name__ == "__main__":
    main()

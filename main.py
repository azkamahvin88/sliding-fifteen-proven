"""Exact 15-puzzle solver.

Method: bucketed A* (Dial buckets by f, deepest g first within an f,
with g<=6 taken first) guided by the maximum of two readings of an
additive (disjoint) pattern database: three groups of five tiles
{1,2,5,6,9}, {3,4,7,8,12}, {10,11,13,14,15}, plus the same tables
read on the transposed board.  Each table entry stored in table.txt
is (pattern value - group Manhattan distance) / 2, packed by the
five tile positions (4 bits each), deflated and base64-encoded as
text.  The heuristic is admissible (each move is charged to exactly
one group), and the search only stops when the goal is taken from
the smallest f bucket, so every answer is proven minimal.  Because
the collapsed tables need not be consistent, a child whose f is
below the current bucket moves the bucket pointer back down, and a
best-g table allows re-expansion at a lower g.
"""
import base64
import os
import sys
import zlib

# --- load pattern tables (once per run) ---
_here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_here, "table.txt"), "rb") as _fh:
    _raw = zlib.decompress(base64.b64decode(_fh.read()))
T = (_raw[:1048576], _raw[1048576:2097152], _raw[2097152:3145728])

GROUPS = ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15))
PERM = GROUPS[0] + GROUPS[1] + GROUPS[2]
TRANS = [(p % 4) * 4 + p // 4 for p in range(16)]
MT = [0] + [TRANS[t - 1] + 1 for t in range(1, 16)]  # mirror tile
NB = []
for _p in range(16):
    _r, _c = _p // 4, _p % 4
    _l = []
    if _r > 0:
        _l.append(_p - 4)
    if _r < 3:
        _l.append(_p + 4)
    if _c > 0:
        _l.append(_p - 1)
    if _c < 3:
        _l.append(_p + 1)
    NB.append(tuple(_l))
GOAL = sum((i + 1) << (4 * i) for i in range(15))

# Per-tile constants.  Node packed value pv layout:
# blank 4 | prev-blank 4<<4 | manhattan 7<<8 | dsum 5<<15 |
# mirror dsum 5<<20 | group deltas 3b each at 25,28,31 |
# mirror group deltas 3b each at 34,37,40.
_slot = [0] * 16
for _s, _t in enumerate(PERM):
    _slot[_t] = _s
TINFO = [None] * 16
for _t in range(1, 16):
    _s = _slot[_t]
    _sm = _slot[MT[_t]]
    _g, _gm = _s // 5, _sm // 5
    _h = _t - 1
    _man = tuple(abs(p // 4 - _h // 4) + abs(p % 4 - _h % 4) for p in range(16))
    _clear = ~(
        15 | (15 << 4) | (127 << 8) | (31 << 15) | (31 << 20)
        | (7 << (25 + 3 * _g)) | (7 << (34 + 3 * _gm))
    )
    TINFO[_t] = (
        4 * _s, 4 * _sm, 20 * _g, 20 * _gm, T[_g], T[_gm],
        _clear, 25 + 3 * _g, 34 + 3 * _gm, _man,
    )
MAN = [None] + [TINFO[t][9] for t in range(1, 16)]


def solve(bl):
    board = 0
    blank = 0
    man = 0
    pos = [0] * 16
    for p, t in enumerate(bl):
        board |= t << (4 * p)
        pos[t] = p
        if t == 0:
            blank = p
        else:
            man += MAN[t][p]
    if board == GOAL:
        return 0
    code = 0
    mcode = 0
    for s, t in enumerate(PERM):
        code |= pos[t] << (4 * s)
        mcode |= TRANS[pos[MT[t]]] << (4 * s)
    M = 0xFFFFF
    d0 = T[0][code & M]
    d1 = T[1][(code >> 20) & M]
    d2 = T[2][code >> 40]
    e0 = T[0][mcode & M]
    e1 = T[1][(mcode >> 20) & M]
    e2 = T[2][mcode >> 40]
    dsum = d0 + d1 + d2
    esum = e0 + e1 + e2
    h = man + 2 * (dsum if dsum >= esum else esum)
    pv = (
        blank | (blank << 4) | (man << 8) | (dsum << 15) | (esum << 20)
        | (d0 << 25) | (d1 << 28) | (d2 << 31)
        | (e0 << 34) | (e1 << 37) | (e2 << 40)
    )
    buckets = [[] for _ in range(128 * 64)]
    mask = [0] * 128
    buckets[h * 64].append((board, pv, code, mcode))
    mask[h] = 1
    best = {board: 0}
    best_get = best.get
    tinfo = TINFO
    nb = NB
    trans = TRANS
    goal = GOAL
    f = h
    while f < 128:
        while f < 128 and mask[f]:
            m = mask[f]
            low = m & 0x7F
            g = (low.bit_length() - 1) if low else (m.bit_length() - 1)
            stack = buckets[f * 64 + g]
            board, pv, code, mcode = stack.pop()
            if not stack:
                mask[f] = m & ~(1 << g)
            if best_get(board, 99) < g:
                continue
            if board == goal:
                return g
            blank = pv & 15
            prev = (pv >> 4) & 15
            man = (pv >> 8) & 127
            dsum = (pv >> 15) & 31
            esum = (pv >> 20) & 31
            ng = g + 1
            for p in nb[blank]:
                if p == prev:
                    continue
                t = (board >> (4 * p)) & 15
                nboard = board ^ (t << (4 * p)) ^ (t << (4 * blank))
                if best_get(nboard, 99) <= ng:
                    continue
                best[nboard] = ng
                sh, shm, gsh, gshm, tg, tgm, clear, dsh, esh, manrow = tinfo[t]
                ncode = code ^ ((p ^ blank) << sh)
                nd = tg[(ncode >> gsh) & M]
                ndsum = dsum + nd - ((pv >> dsh) & 7)
                nmcode = mcode ^ ((trans[p] ^ trans[blank]) << shm)
                ne = tgm[(nmcode >> gshm) & M]
                nesum = esum + ne - ((pv >> esh) & 7)
                nman = man + manrow[blank] - manrow[p]
                npv = (
                    (pv & clear) | p | (blank << 4) | (nman << 8)
                    | (ndsum << 15) | (nesum << 20)
                    | (nd << dsh) | (ne << esh)
                )
                nf = ng + nman + 2 * (ndsum if ndsum >= nesum else nesum)
                buckets[nf * 64 + ng].append((nboard, npv, ncode, nmcode))
                mask[nf] |= 1 << ng
                if nf < f:
                    f = nf
        if f < 128 and not mask[f]:
            f += 1
    raise ValueError("unsolvable board")


def main():
    in_dir = "/input"
    data = None
    out_path = None
    if os.path.isdir(in_dir):
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
        if names:
            name = sorted(names)[0]
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            os.makedirs("/output", exist_ok=True)
            out_path = os.path.join("/output", name[:-3] + ".out")
    if data is None:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    answers = [
        str(solve(nums[i:i + 16])) for i in range(0, len(nums) - 15, 16)
    ]
    text = "\n".join(answers) + ("\n" if answers else "")
    if out_path is not None:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()

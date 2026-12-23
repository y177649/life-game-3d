from ca import *
N = 60
for g in SPEC['gun']:
    line, slot = g['line'], g['slot']; core = np.sort(pack(g['cells'])); xyz = unpack(core)
    w = World(core, 0, xyz.min(0) - 80, xyz.max(0) + 80)
    d = tuple(line[0])
    snaps = []; same = 0; back = None; bad = 0; first_slow = None
    s48 = np.sort(pack(slow_dense(xyz, 48))); same_slow = np.array_equal(s48, np.sort(step(core, 48)))
    maxpop = 0; ref = None
    for T in range(12, 48 * N + 1, 12):
        w.advance(12); w.purge(); maxpop = max(maxpop, len(w.c))
        if T % 48 == 0:
            snaps.append(np.sort(w.c))
            # core + forward ships of slots slot.. + the rest (backward ships)
            c = set(w.c.tolist())
            core_ok = set(core.tolist()) <= c
            rest = c - set(core.tolist())
            outs = {i for _, i in w.out}
            for s in range(slot, T // 48 + 2):
                sh = set(ship_at(line, s, T).tolist())
                if line_id(line, s) not in outs and s < slot + T // 48:
                    if sh <= rest: rest -= sh
                    else: bad += 1
            bl = [[-v for v in d], 24, [-7 * v for v in d]]
            for s in range(0, T // 48):
                if line_id(bl, s) in outs: continue
                sh = set(ship_at(bl, s, T).tolist())
                if sh <= rest: rest -= sh
                else: bad += 1
            if rest or not core_ok: bad += 1
    k0 = next(i for i in range(len(snaps)) if all(np.array_equal(snaps[i], snaps[j]) for j in range(i, len(snaps))))
    fwd = [i for _, i in w.out if i[1] == d]; bw = [i for _, i in w.out if i[1] != d]
    exp = [line_id(line, slot + j) for j in range(len(fwd))]
    b0 = sorted(bw, key=lambda q: q[3]); dt = {b0[i+1][3] - b0[i][3] for i in range(len(b0) - 1)}
    print(d, 'slow48', same_slow, 'fwd', len(fwd), 'exact slots', sorted(fwd) == sorted(exp), 'backward', len(bw), 'dt', dt,
          'same lateral', len({(q[0], q[1], q[2]) for q in bw}), b0[0], 'core+ships bad', bad, 'steady from T=', 48 * (k0 + 1), 'maxpop', maxpop, 'strange', w.strange, flush=True)

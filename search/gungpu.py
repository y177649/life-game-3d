"""3次元のグライダー銃の GPU 探索（NVRTC + ctypes）

盤面: NX × NY × ZB（ZB は 32 か 64。z 方向を1ワードにビット詰め）。外側1層は「吸収壁」で、
毎世代そこに入ったセルを消して数える（＝外へ出た数）。

GPU は1世代ごとに、種ごとに
  - 盤面全体のハッシュ（順番によらない和）
  - その世代に壁で消えたセルの数
を記録する（直近 H 世代ぶんの輪バッファ）。T 世代後にこの記録だけを CPU に返す。
CPU は「最後の区間で状態が周期 p でくり返し、しかも1周期に1個以上のセルが壁に届く」種を
銃の候補として取り出し、初期状態だけを GPU から受け取って確認に回す。
"""
import ctypes as C

import numpy as np

import gpu3d

cu, nvrtc, _chk = gpu3d.cu, gpu3d.nvrtc, gpu3d._chk
cu.cuMemsetD32Async.argtypes = [C.c_uint64, C.c_uint, C.c_size_t, C.c_void_p]
cu.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]

KERNEL = r'''
typedef WORD W;
#define NXY (NX * NY)
__device__ __forceinline__ void add1(W &c0, W &c1, W &c2, W &c3, W &c4, W x) {
    W k = c0 & x; c0 ^= x; W k2 = c1 & k; c1 ^= k; k = c2 & k2; c2 ^= k2; k2 = c3 & k; c3 ^= k; c4 ^= k2;
}
__device__ __forceinline__ W eq(W c0, W c1, W c2, W c3, W c4, int t) {
    return ((t & 1) ? c0 : ~c0) & ((t & 2) ? c1 : ~c1) & ((t & 4) ? c2 : ~c2) & ((t & 8) ? c3 : ~c3) & ((t & 16) ? c4 : ~c4);
}
__device__ __forceinline__ unsigned hsh(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}
extern "C" __global__ void stepA(const W* __restrict__ a, W* __restrict__ b, unsigned birth, unsigned survive,
                                 int nwords, unsigned* hist, unsigned* khist, int slot, int nslot)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nwords) return;                       // nwords は 32 の倍数なので、warp ごと抜ける
    int s = i / NXY, r = i - s * NXY, x = r / NY, y = r - x * NY, base = s * NXY;
    W c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    #pragma unroll
    for (int dx = -1; dx <= 1; dx++) {
        #pragma unroll
        for (int dy = -1; dy <= 1; dy++) {
            int xx = x + dx, yy = y + dy;
            W w = (xx >= 0 && xx < NX && yy >= 0 && yy < NY) ? a[base + xx * NY + yy] : (W)0;
            add1(c0, c1, c2, c3, c4, w);
            add1(c0, c1, c2, c3, c4, (w << 1) | (w >> (ZB - 1)));   // z の端のビットはいつも 0（壁）
            add1(c0, c1, c2, c3, c4, (w >> 1) | (w << (ZB - 1)));
        }
    }
    W me = a[i], born = 0, stay = 0;
    #pragma unroll
    for (int t = 0; t <= 26; t++) {
        if ((birth >> t) & 1) born |= eq(c0, c1, c2, c3, c4, t);
        if ((survive >> t) & 1) stay |= eq(c0, c1, c2, c3, c4, t + 1);
    }
    W nw = (me & stay) | (~me & born);
    W wall = (x == 0 || x == NX - 1 || y == 0 || y == NY - 1) ? ~(W)0 : ((W)1 | ((W)1 << (ZB - 1)));
    W killed = nw & wall; nw &= ~wall;
    b[i] = nw;
    unsigned hv = 0;
    if (nw) {
        unsigned long long v = (unsigned long long)nw;
        hv = hsh((unsigned)v * 0x9e3779b1U ^ hsh(2u * r + 1u)) + hsh((unsigned)(v >> 32) * 0x85ebca6bU ^ hsh(2u * r + 2u));
    }
    unsigned kv = (ZB == 64) ? __popcll((unsigned long long)killed) : __popc((unsigned)killed);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        hv += __shfl_down_sync(0xffffffffU, hv, off);
        kv += __shfl_down_sync(0xffffffffU, kv, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&hist[s * nslot + slot], hv);
        if (kv) atomicAdd(&khist[s * nslot + slot], kv);
    }
    if (r == 0) {                                  // 次の世代の欄を空ける（この世代の欄とは別なので競合しない）
        int nx = (slot + 1) % nslot;
        hist[s * nslot + nx] = 0; khist[s * nslot + nx] = 0;
    }
}

__device__ __forceinline__ int cellR(unsigned key, float dens, int sx, int sy, int sz, int i, int j, int k) {
    if (i < 0 || j < 0 || k < 0 || i >= sx || j >= sy || k >= sz) return 0;
    unsigned h = hsh(key ^ hsh((unsigned)(i * 400 + j * 20 + k) + 0x9e3779b9U));
    return (float)(h >> 8) * (1.0f / 16777216.0f) < dens;
}
// 対称な種。sym: 0 なし, 1 x鏡映, 2 x,y鏡映, 3 x,y,z鏡映, 4 z軸180度回転, 5 y=z対角, 6 x鏡映+対角
extern "C" __global__ void seed(W* __restrict__ w, unsigned char* __restrict__ meta, unsigned seed, int nwords)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nwords) return;
    int b = t / NXY, r = t - b * NXY, X = r / NY, Y = r - X * NY;
    unsigned key = hsh(seed * 0x9e3779b9U + (unsigned)b * 0x85ebca6bU + 1U);
    unsigned p1 = hsh(key + 11), p2 = hsh(key + 22);
    float dens = DMIN + (DMAX - DMIN) * (float)(p1 >> 8) * (1.0f / 16777216.0f);
    int span = SMAX - SMIN + 1;
    int sx = SMIN + (int)(p2 % span), sy = SMIN + (int)((p2 / span) % span), sz = SMIN + (int)((p2 / (span * span)) % span);
    int sym = (int)((p2 / (span * span * span)) % 7U);
    if (r == 0) { meta[4 * b] = sym; meta[4 * b + 1] = sx; meta[4 * b + 2] = sy; meta[4 * b + 3] = sz; }
    int mx = (sym == 1 || sym == 2 || sym == 3 || sym == 4 || sym == 6), my = (sym == 2 || sym == 3), mz = (sym == 3);
    int cx = mx ? 2 * sx : sx, cy = my ? 2 * sy : sy, cz = mz ? 2 * sz : sz;
    if (sym == 5 || sym == 6) { int m = cy > cz ? cy : cz; cy = cz = m; }
    int ox = (NX - cx) / 2, oy = (NY - cy) / 2, oz = (ZB - cz) / 2;
    int x = X - ox, y = Y - oy;
    W word = 0;
    if (x >= 0 && x < cx && y >= 0 && y < cy) {
        for (int z = 0; z < cz; z++) {
            int i = x, j = y, k = z, v;
            if (mx) i = (x < sx) ? sx - 1 - x : x - sx;
            if (my) j = (y < sy) ? sy - 1 - y : y - sy;
            if (mz) k = (z < sz) ? sz - 1 - z : z - sz;
            if (sym == 4 && x < sx) j = sy - 1 - y;          // x<0 側は y も反転（z 軸まわり180度）
            v = cellR(key, dens, sx, sy, sz, i, j, k);
            if (sym == 5 || sym == 6) v |= cellR(key, dens, sx, sy, sz, i, k, j);
            if (v) word |= (W)1 << (z + oz);
        }
    }
    w[t] = word;
}
'''


class GunGPU:
    def __init__(self, nx=48, ny=48, zb=64, smin=4, smax=8, dmin=0.2, dmax=0.5):
        assert zb in (32, 64) and (nx * ny) % 32 == 0
        self.nx, self.ny, self.zb = nx, ny, zb
        self.dtype = np.uint64 if zb == 64 else np.uint32
        self.wsize = zb // 8
        G = gpu3d.GPU()   # 文脈（context）は既存のクラスで作る
        self.ctx = G.ctx
        src = (f"#define WORD {'unsigned long long' if zb == 64 else 'unsigned'}\n#define NX {nx}\n#define NY {ny}\n#define ZB {zb}\n"
               f"#define SMIN {smin}\n#define SMAX {smax}\n#define DMIN {dmin}f\n#define DMAX {dmax}f\n" + KERNEL)
        major, minor = C.c_int(), C.c_int(); dev = C.c_int(); cu.cuDeviceGet(C.byref(dev), 0)
        cu.cuDeviceGetAttribute(C.byref(major), 75, dev); cu.cuDeviceGetAttribute(C.byref(minor), 76, dev)
        prog = C.c_void_p()
        _chk(nvrtc.nvrtcCreateProgram(C.byref(prog), src.encode(), b"gun.cu", 0, None, None), "nvrtcCreate")
        opts = (C.c_char_p * 1)(f"--gpu-architecture=sm_{major.value}{minor.value}".encode())
        if nvrtc.nvrtcCompileProgram(prog, 1, opts) != 0:
            n = C.c_size_t(); nvrtc.nvrtcGetProgramLogSize(prog, C.byref(n))
            log = C.create_string_buffer(n.value); nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode())
        n = C.c_size_t(); nvrtc.nvrtcGetCUBINSize(prog, C.byref(n))
        cubin = C.create_string_buffer(n.value); nvrtc.nvrtcGetCUBIN(prog, cubin)
        self.mod = C.c_void_p(); _chk(cu.cuModuleLoadData(C.byref(self.mod), cubin), "cuModuleLoadData")
        self.fn_step = C.c_void_p(); _chk(cu.cuModuleGetFunction(C.byref(self.fn_step), self.mod, b"stepA"), "fn")
        self.fn_seed = C.c_void_p(); _chk(cu.cuModuleGetFunction(C.byref(self.fn_seed), self.mod, b"seed"), "fn")

    def unpack(self, words):
        """(..., NX, NY) のワード → (..., NX, NY, ZB) の 0/1"""
        b = words.astype(self.dtype).view(np.uint8).reshape(words.shape + (self.wsize,))
        return np.unpackbits(b, axis=-1, bitorder="little").astype(np.int8)

    def pack(self, cells):
        b = np.packbits(cells.astype(np.uint8), axis=-1, bitorder="little")
        return np.ascontiguousarray(b).view(self.dtype).reshape(cells.shape[:-1])


def _alloc(n):
    p = C.c_uint64(); _chk(cu.cuMemAlloc_v2(C.byref(p), C.c_size_t(n)), "cuMemAlloc"); return p


def _host(n, ctype):
    p = C.c_void_p(); _chk(cu.cuMemAllocHost_v2(C.byref(p), C.c_size_t(n * C.sizeof(ctype))), "cuMemAllocHost")
    return np.ctypeslib.as_array((ctype * n).from_address(p.value))


class GunSlot:
    """1バッチ分の作業場所。種づくり → T 世代 → 記録（ハッシュと壁で消えた数）をホストへ、を一気に予約する。"""

    def __init__(self, g, batch, T, H):
        self.g, self.batch, self.T, self.H = g, batch, T, H
        self.nwords = batch * g.nx * g.ny; self.nbytes = self.nwords * g.wsize
        self.stream = C.c_void_p(); _chk(cu.cuStreamCreate(C.byref(self.stream), 1), "cuStreamCreate")
        self.work = [_alloc(self.nbytes), _alloc(self.nbytes)]
        self.init = _alloc(self.nbytes)
        self.dhist, self.dkhist = _alloc(batch * H * 4), _alloc(batch * H * 4)
        self.dmeta = _alloc(batch * 4)
        self.hist = _host(batch * H, C.c_uint32).reshape(batch, H)
        self.khist = _host(batch * H, C.c_uint32).reshape(batch, H)
        self.meta = _host(batch * 4, C.c_uint8).reshape(batch, 4)
        self.up = None

    def _args(self, *vals):
        self._keep = vals
        return (C.c_void_p * len(vals))(*[C.cast(C.pointer(v), C.c_void_p) for v in vals])

    def enqueue(self, rule_masks, seed=None, cells=None):
        """seed から種を作る。cells（(batch,NX,NY,ZB) の 0/1）を渡すと、それを初期状態にする（確認用）。"""
        g = self.g; st = self.stream
        bm, sm = C.c_uint(rule_masks[0]), C.c_uint(rule_masks[1])
        nw = C.c_int(self.nwords); H = C.c_int(self.H)
        _chk(cu.cuMemsetD32Async(self.dhist.value, 0, self.batch * self.H, st), "memset")
        _chk(cu.cuMemsetD32Async(self.dkhist.value, 0, self.batch * self.H, st), "memset")
        if cells is None:
            sd = C.c_uint(seed & 0xFFFFFFFF)
            a = self._args(self.work[0], self.dmeta, sd, nw)
            _chk(cu.cuLaunchKernel(g.fn_seed, (self.nwords + 255) // 256, 1, 1, 256, 1, 1, 0, st, a, None), "seed")
            _chk(gpu3d.cu.cuMemcpyDtoHAsync_v2(self.meta.ctypes.data, self.dmeta.value, self.batch * 4, st), "DtoH meta")
        else:
            self.up = np.ascontiguousarray(g.pack(cells))
            _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(self.work[0].value, self.up.ctypes.data, self.nbytes, st), "HtoD")
        _chk(gpu3d.cu.cuMemcpyDtoDAsync_v2(self.init.value, self.work[0].value, self.nbytes, st), "DtoD")
        blocks = (self.nwords + 255) // 256
        keep = []
        for t in range(self.T):
            slot = C.c_int(t % self.H)
            vals = (self.work[0], self.work[1], bm, sm, nw, self.dhist, self.dkhist, slot, H)
            keep.append(vals)
            a = (C.c_void_p * 9)(*[C.cast(C.pointer(v), C.c_void_p) for v in vals])
            keep.append(a)
            _chk(cu.cuLaunchKernel(g.fn_step, blocks, 1, 1, 256, 1, 1, 0, st, a, None), "step")
            self.work.reverse()
        self._keep_launch = keep
        _chk(gpu3d.cu.cuMemcpyDtoHAsync_v2(self.hist.ctypes.data, self.dhist.value, self.batch * self.H * 4, st), "DtoH")
        _chk(gpu3d.cu.cuMemcpyDtoHAsync_v2(self.khist.ctypes.data, self.dkhist.value, self.batch * self.H * 4, st), "DtoH")

    def wait(self):
        _chk(cu.cuStreamSynchronize(self.stream), "sync")
        # 輪バッファを時間順に並べ直す（最後の列が第 T 世代）
        k = self.T % self.H
        return np.roll(self.hist, -k, axis=1).copy(), np.roll(self.khist, -k, axis=1).copy(), self.meta.copy()

    def initial(self, idx):
        """idx 番目の種の初期状態（(NX,NY,ZB) の 0/1）"""
        g = self.g; per = g.nx * g.ny
        out = np.empty((g.nx, g.ny), g.dtype)
        _chk(cu.cuMemcpyDtoH_v2(out.ctypes.data, self.init.value + idx * per * g.wsize, per * g.wsize), "DtoH init")
        return g.unpack(out)

    def final(self):
        """第 T 世代の状態をすべて返す（確認用。遅い）"""
        g = self.g
        out = np.empty((self.batch, g.nx, g.ny), g.dtype)
        _chk(cu.cuMemcpyDtoH_v2(out.ctypes.data, self.work[0].value, self.nbytes), "DtoH final")
        return g.unpack(out)


def find_periodic(hist, khist, pmax, window):
    """最後の window 世代が周期 p（≦ pmax）でくり返し、壁で消えたセルが window 内で 1 個以上ある種を探す。
    返り値: [(種の番号, 周期, window 内で消えた数)]"""
    H = hist.shape[1]
    assert window + pmax <= H
    kill = khist[:, -window:].sum(1)
    live = np.nonzero((kill > 0) & (hist[:, -1] != 0))[0]
    out = []
    for i in live:
        h = hist[i]
        for p in range(1, pmax + 1):
            if h[-1] == h[-1 - p] and np.array_equal(h[-window:], h[-window - p:-p]):
                out.append((int(i), p, int(kill[i]))); break
    return out

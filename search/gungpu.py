"""3次元のグライダー銃の GPU 探索（NVRTC + ctypes）

盤面: NX × NY × ZB（ZB は 32 か 64。z 方向を1ワードにビット詰め）。外側1層は「吸収壁」で、
毎世代そこに入ったセルを消して数える（＝外へ出た数）。

効率のための工夫
  - 種はふつう 5〜35 世代で消えるか止まる（12月12日に測定）。そこで、数世代ごとに GPU 上で
    「決着したか」を調べ、決着した種の場所にはすぐ新しい種を入れる（固定の世代数は回さない）。
  - 決着の判定: 盤面全体のハッシュが周期 p でくり返す（直近 win 世代ぶん一致）。
      セルが 0 → EMPTY、周期的で1周期に壁で消えたセルが 0 → SETTLED（振動子・静物。この先も変わらない）
      周期的で壁にセルが届く → CAND（銃の候補）、tmax 世代たっても周期的でない → LONG（CPU で詳しく調べる）
    盤面は決定的なので、一度くり返した状態はその後もずっとくり返す。銃を見落とすことはない。
  - ルールはコンパイル時の定数としてカーネルに埋め込む（使わない数の判定を省く）。
  - 隣の数は、列ごとの3セルの和（全加算器）を9列ぶん、桁ごとに足し合わせて求める（ビットスライス加算）。
  - warp（32 列）とその周りが全部空なら計算を省く（箱の大部分は空なので）。
"""
import ctypes as C

import numpy as np

import gpu3d

cu, nvrtc, _chk = gpu3d.cu, gpu3d.nvrtc, gpu3d._chk
cu.cuMemsetD32Async.argtypes = [C.c_uint64, C.c_uint, C.c_size_t, C.c_void_p]
cu.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]

ST_RUN, ST_EMPTY, ST_SETTLED, ST_CAND, ST_LONG = 0, 1, 2, 3, 4
STATUS_NAMES = {ST_RUN: "run", ST_EMPTY: "empty", ST_SETTLED: "settled", ST_CAND: "cand", ST_LONG: "long"}

KERNEL = r'''
typedef WORD W;
#define NXY (NX * NY)
__device__ __forceinline__ W rotl1(W w) { return (w << 1) | (w >> (ZB - 1)); }
__device__ __forceinline__ W rotr1(W w) { return (w >> 1) | (w << (ZB - 1)); }
__device__ __forceinline__ void fa(W a, W b, W c, W &s, W &k) { W t = a ^ b; s = t ^ c; k = (a & b) | (c & t); }
__device__ __forceinline__ void ha(W a, W b, W &s, W &k) { s = a ^ b; k = a & b; }
// 9 本のビット列の和（各レーン 0〜9）を 4 桁（1,2,4,8）で返す
__device__ __forceinline__ void pop9(const W* x, W &b0, W &b1, W &b2, W &b3) {
    W s0, k0, s1, k1, s2, k2, u, v, p, q, p1, q1, r0, r1;
    fa(x[0], x[1], x[2], s0, k0); fa(x[3], x[4], x[5], s1, k1); fa(x[6], x[7], x[8], s2, k2);
    fa(s0, s1, s2, u, v);      // u: 1, v: 2
    fa(k0, k1, k2, p, q);      // p: 2, q: 4
    ha(p, v, p1, q1);          // p1: 2, q1: 4
    ha(q, q1, r0, r1);         // r0: 4, r1: 8
    b0 = u; b1 = p1; b2 = r0; b3 = r1;
}
__device__ __forceinline__ W eq(W c0, W c1, W c2, W c3, W c4, int t) {
    return ((t & 1) ? c0 : ~c0) & ((t & 2) ? c1 : ~c1) & ((t & 4) ? c2 : ~c2) & ((t & 8) ? c3 : ~c3) & ((t & 16) ? c4 : ~c4);
}
__device__ __forceinline__ unsigned hsh(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}

// 1 世代。hist/khist の slot 番目に、盤面のハッシュと壁で消えた数を書く
extern "C" __global__ void step(const W* __restrict__ a, W* __restrict__ b, int nwords,
                                unsigned* __restrict__ hist, unsigned* __restrict__ khist, int slot, int nslot, int nsoup)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nwords) return;                       // nwords は 32 の倍数なので、warp ごと抜ける
    int s = i / NXY, r = i - s * NXY, x = r / NY, y = r - x * NY, base = s * NXY;
    W nbw[9], any = 0;
    #pragma unroll
    for (int dx = -1; dx <= 1; dx++) {
        #pragma unroll
        for (int dy = -1; dy <= 1; dy++) {
            int xx = x + dx, yy = y + dy, n = (dx + 1) * 3 + (dy + 1);
            nbw[n] = (xx >= 0 && xx < NX && yy >= 0 && yy < NY) ? a[base + xx * NY + yy] : (W)0;
            any |= nbw[n];
        }
    }
    if (__all_sync(0xffffffffU, any == 0)) {      // warp の 32 列とその周りが全部空なら、次も空（0 個で生まれるルールは使わない）
        b[i] = 0;
        if (r == 0) {
            int nx = (slot + 1) % nslot;
            hist[(size_t)nx * nsoup + s] = 0; khist[(size_t)nx * nsoup + s] = 0;
        }
        return;
    }
    W sv[9], cv[9];
    #pragma unroll
    for (int n = 0; n < 9; n++) {
        W w = nbw[n], wl = rotl1(w), wr = rotr1(w); // z の端のビットはいつも 0（壁）なので、回しても外は 0
        fa(w, wl, wr, sv[n], cv[n]);               // この列の 3 セルの和 = sv + 2 cv
    }
    W a0, a1, a2, a3, c0, c1, c2, c3;
    pop9(sv, a0, a1, a2, a3); pop9(cv, c0, c1, c2, c3);
    W t1, k1, t2, k2, t3, k3;                     // 合計（自分を含む 27 セル）= a + 2c、5 桁
    ha(a1, c0, t1, k1); fa(a2, c1, k1, t2, k2); fa(a3, c2, k2, t3, k3);
    W t0 = a0, t4 = c3 ^ k3;
    W me = a[i], born = 0, stay = 0;
    #pragma unroll
    for (int t = 0; t <= 26; t++) {
        if ((BMASK >> t) & 1u) born |= eq(t0, t1, t2, t3, t4, t);        // 死: 合計 = 隣の数
        if ((SMASK >> t) & 1u) stay |= eq(t0, t1, t2, t3, t4, t + 1);    // 生: 合計 = 隣の数 + 1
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
        atomicAdd(&hist[(size_t)slot * nsoup + s], hv);
        if (kv) atomicAdd(&khist[(size_t)slot * nsoup + s], kv);
    }
    if (r == 0) {                                  // 次の世代の欄を空ける（この世代の欄とは別なので競合しない）
        int nx = (slot + 1) % nslot;
        hist[(size_t)nx * nsoup + s] = 0; khist[(size_t)nx * nsoup + s] = 0;
    }
}

// 決着したかを調べる（1 スレッド = 1 つの種）。g = これまでに進めた世代数（step を呼んだ回数）
extern "C" __global__ void check(const unsigned* __restrict__ hist, const unsigned* __restrict__ khist,
                                 const int* __restrict__ bg, int g, int nslot, int nsoup, int pmax, int win, int tmax,
                                 int* __restrict__ status, int* __restrict__ info)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nsoup) return;
    int age = g - bg[s];
    #define HH(j) hist[(size_t)((j) % nslot) * nsoup + s]
    #define KK(j) khist[(size_t)((j) % nslot) * nsoup + s]
    int st = 0, inf = 0;
    if (age >= 1) {
        unsigned last = HH(g - 1);
        if (last == 0) st = 1;                                   // EMPTY
        else {
            // 輪の中で使えるのは直近 nslot-1 世代（step が次の欄を先に空けるため）
            for (int p = 1; p <= pmax && p + win <= age && p + win < nslot; p++) {
                if (HH(g - 1 - p) != last) continue;
                bool ok = true;
                for (int q = 1; q < win; q++) {
                    if (HH(g - 1 - q) != HH(g - 1 - q - p)) { ok = false; break; }
                }
                if (ok) {
                    unsigned kill = 0;
                    for (int q = 0; q < p; q++) kill += KK(g - 1 - q);
                    st = kill ? 3 : 2; inf = p; break;           // CAND : SETTLED
                }
            }
            if (st == 0 && age >= tmax) st = 4;                  // LONG
        }
    }
    status[s] = st; info[s] = inf;
}

// (salt, 番号) の 64 ビットの 1 対 1 の混ぜ（splitmix64 の仕上げ）。上半分をセルの 2 つ目の鍵にする。
// 以前は 32 ビットの鍵 hsh(番号 * 定数 + salt) だけで種を決めていたので、1 つのルールで作れる種が 2^32 通りしかなく、
// 周を重ねると同じ種をくり返していた（周 4 の 3,6/5 の種の 58.8% が周 1・2 と同じ。RESEARCH_LOG 28 節）
__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ int cellR(unsigned key, unsigned key2, float dens, int sx, int sy, int sz, int i, int j, int k) {
    if (i < 0 || j < 0 || k < 0 || i >= sx || j >= sy || k >= sz) return 0;
    unsigned h = hsh(key ^ hsh((unsigned)(i * 400 + j * 20 + k) + 0x9e3779b9U + key2));
    return (float)(h >> 8) * (1.0f / 16777216.0f) < dens;
}
// 指定した場所（slots）に、番号 ids の対称な種を入れる。
// sym: 0 なし, 1 x鏡映, 2 x,y鏡映, 3 x,y,z鏡映, 4 z軸180度回転, 5 y=z対角, 6 x鏡映+対角
extern "C" __global__ void seed(W* __restrict__ w, W* __restrict__ init, unsigned char* __restrict__ meta,
                                const int* __restrict__ slots, const unsigned* __restrict__ ids, int nlist,
                                unsigned salt, int* __restrict__ bg, int g, int* __restrict__ ktot, int* __restrict__ kfirst)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nlist * NXY) return;
    int j = t / NXY, r = t - j * NXY, X = r / NY, Y = r - X * NY;
    int b = slots[j];
    unsigned key = hsh(ids[j] * 0x9e3779b9U + salt);     // 密度・大きさ・対称を決める（以前と同じ）
    unsigned p1 = hsh(key + 11), p2 = hsh(key + 22);
    float dens = DMIN + (DMAX - DMIN) * (float)(p1 >> 8) * (1.0f / 16777216.0f);
    int span = SMAX - SMIN + 1;
    int sx = SMIN + (int)(p2 % span), sy = SMIN + (int)((p2 / span) % span), sz = SMIN + (int)((p2 / (span * span)) % span);
    int sym = SYMLIST[(p2 / (span * span * span)) % (unsigned)NSYM];   // 使う対称だけから選ぶ（既定は 7 種類すべて）
    if (r == 0) { meta[4 * b] = sym; meta[4 * b + 1] = sx; meta[4 * b + 2] = sy; meta[4 * b + 3] = sz; bg[b] = g; ktot[b] = 0; kfirst[b] = -1; }
    int mx = (sym == 1 || sym == 2 || sym == 3 || sym == 4 || sym == 6), my = (sym == 2 || sym == 3), mz = (sym == 3);
    int cx = mx ? 2 * sx : sx, cy = my ? 2 * sy : sy, cz = mz ? 2 * sz : sz;
    if (sym == 5 || sym == 6) { int m = cy > cz ? cy : cz; cy = cz = m; }
    int ox = (NX - cx) / 2, oy = (NY - cy) / 2, oz = (ZB - cz) / 2;
    int x = X - ox, y = Y - oy;
    W word = 0;
    if (x >= 0 && x < cx && y >= 0 && y < cy) {
        // セルを決める 2 つ目の鍵（種がある列だけで計算する。64 ビットの掛け算は重いので）。key が同じ (salt, 番号) の組でも、
        // key2 は 64 ビットの 1 対 1 の混ぜの上半分なので、まず必ず違う（2^-32）。これで種は (salt, 番号) ごとに違う
        unsigned key2 = (unsigned)(mix64(((unsigned long long)salt << 32) | (unsigned long long)ids[j]) >> 32);
        for (int z = 0; z < cz; z++) {
            int i = x, jj = y, k = z, v;
            if (mx) i = (x < sx) ? sx - 1 - x : x - sx;
            if (my) jj = (y < sy) ? sy - 1 - y : y - sy;
            if (mz) k = (z < sz) ? sz - 1 - z : z - sz;
            if (sym == 4 && x < sx) jj = sy - 1 - y;          // x<0 側は y も反転（z 軸まわり180度）
            v = cellR(key, key2, dens, sx, sy, sz, i, jj, k);
            if (sym == 5 || sym == 6) v |= cellR(key, key2, dens, sx, sy, sz, i, k, jj);
            if (v) word |= (W)1 << (z + oz);
        }
    }
    size_t o = (size_t)b * NXY + r;
    w[o] = word; init[o] = word;
}

// 部品を組み合わせた種を slots の場所に入れる（振動子どうしの衝突などを調べるとき）。
// desc は種ごとに int 8 個: (一覧の番号, dx, dy, dz) × 2。番号が負の部品は使わない。
// 一覧 cl のセルは x | y << 8 | z << 16 に詰めてあり、cloff[id]〜cloff[id+1] が番号 id の部品。
extern "C" __global__ void place(W* __restrict__ w, W* __restrict__ init, unsigned char* __restrict__ meta,
                                 const int* __restrict__ slots, const int* __restrict__ desc, int nlist,
                                 const int* __restrict__ cl, const int* __restrict__ cloff, int* __restrict__ bg, int g,
                                 int* __restrict__ ktot, int* __restrict__ kfirst)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nlist * NXY) return;
    int j = t / NXY, r = t - j * NXY, X = r / NY, Y = r - X * NY;
    int b = slots[j];
    const int* d = desc + 8 * j;
    W word = 0;
    for (int part = 0; part < 2; part++) {
        int id = d[4 * part];
        if (id < 0) continue;
        int ox = d[4 * part + 1], oy = d[4 * part + 2], oz = d[4 * part + 3], e = cloff[id + 1];
        for (int k = cloff[id]; k < e; k++) {
            int c = cl[k];
            int x = (c & 255) + ox, y = ((c >> 8) & 255) + oy, z = ((c >> 16) & 255) + oz;
            if (x == X && y == Y && z >= 0 && z < ZB) word |= (W)1 << z;
        }
    }
    size_t o = (size_t)b * NXY + r;
    w[o] = word; init[o] = word;
    if (r == 0) { meta[4 * b] = 255; meta[4 * b + 1] = 0; meta[4 * b + 2] = 0; meta[4 * b + 3] = 0; bg[b] = g; ktot[b] = 0; kfirst[b] = -1; }
}

// 種ごとに、生まれてから壁で消えたセルの合計と、最初に消えた世代（年齢）、最後の盤面のハッシュを記録する
// （グライダーを当てる探索で「グライダーの行き先が変わったか」「触媒が元に戻ったか」を調べるため）
extern "C" __global__ void acc(const unsigned* __restrict__ hist, const unsigned* __restrict__ khist, const int* __restrict__ bg,
                               int g, int chunk, int nslot, int nsoup, int* __restrict__ ktot, int* __restrict__ kfirst,
                               unsigned* __restrict__ last)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nsoup) return;
    int b0 = bg[s], tot = ktot[s], first = kfirst[s];
    for (int j = g - chunk; j < g; j++) {
        if (j < b0) continue;
        unsigned k = khist[(size_t)(j % nslot) * nsoup + s];
        if (k) { tot += (int)k; if (first < 0) first = j - b0 + 1; }
    }
    ktot[s] = tot; kfirst[s] = first;
    last[s] = hist[(size_t)((g - 1) % nslot) * nsoup + s];
}
'''

_CTX = None


def context():
    """CUDA の文脈は1つだけ作って使い回す"""
    global _CTX
    if _CTX is None:
        _CTX = gpu3d.GPU()
    return _CTX


def rule_masks(rule):
    """Bays 式 "生存/誕生" → (誕生のビット, 生存のビット)"""
    return gpu3d.masks(rule)


class Kernels:
    """ルールと盤面の大きさを埋め込んでコンパイルしたカーネル"""

    def __init__(self, rule, nx=32, ny=32, zb=32, smin=4, smax=8, dmin=0.2, dmax=0.5, syms="0123456"):
        """syms: ランダムな種に使う対称の番号を並べた文字列（seed カーネルの sym。同じ番号を重ねると重みになる）。
        既定の "0123456" は 7 種類を同じ割合で使う（以前と同じ種になる）"""
        assert zb in (32, 64) and (nx * ny) % 32 == 0
        assert syms and all(ch in "0123456" for ch in syms), syms
        self.syms = syms
        ctx = context()
        self.rule, self.nx, self.ny, self.zb = rule, nx, ny, zb
        self.dtype = np.uint64 if zb == 64 else np.uint32
        self.wsize = zb // 8
        bm, sm = rule_masks(rule)
        assert bm & 1 == 0, "0 個で生まれるルールは扱わない（空の場所の計算を省いているため）"
        src = (f"#define WORD {'unsigned long long' if zb == 64 else 'unsigned'}\n#define NX {nx}\n#define NY {ny}\n#define ZB {zb}\n"
               f"#define BMASK {bm}u\n#define SMASK {sm}u\n"
               f"#define SMIN {smin}\n#define SMAX {smax}\n#define DMIN {dmin}f\n#define DMAX {dmax}f\n"
               f"#define NSYM {len(syms)}\n__constant__ int SYMLIST[NSYM] = {{{','.join(syms)}}};\n" + KERNEL)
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
        nvrtc.nvrtcDestroyProgram(C.byref(prog))
        self.mod = C.c_void_p(); _chk(cu.cuModuleLoadData(C.byref(self.mod), cubin), "cuModuleLoadData")
        self.fn = {}
        for name in ("step", "check", "seed", "place", "acc"):
            f = C.c_void_p(); _chk(cu.cuModuleGetFunction(C.byref(f), self.mod, name.encode()), "fn " + name)
            self.fn[name] = f

    def unload(self):
        cu.cuModuleUnload(self.mod)

    def unpack(self, words):
        """(..., NX, NY) のワード → (..., NX, NY, ZB) の 0/1"""
        b = np.ascontiguousarray(words.astype(self.dtype)).view(np.uint8).reshape(words.shape + (self.wsize,))
        return np.unpackbits(b, axis=-1, bitorder="little").astype(np.int8)

    def pack(self, cells):
        b = np.packbits(cells.astype(np.uint8), axis=-1, bitorder="little")
        return np.ascontiguousarray(b).view(self.dtype).reshape(cells.shape[:-1])


def _alloc(n):
    p = C.c_uint64(); _chk(cu.cuMemAlloc_v2(C.byref(p), C.c_size_t(n)), "cuMemAlloc"); return p


def _host(n, ctype):
    p = C.c_void_p(); _chk(cu.cuMemAllocHost_v2(C.byref(p), C.c_size_t(n * C.sizeof(ctype))), "cuMemAllocHost")
    return np.ctypeslib.as_array((ctype * n).from_address(p.value))


def _launch(f, nthreads, stream, *vals):
    args = (C.c_void_p * len(vals))(*[C.cast(C.pointer(v), C.c_void_p) for v in vals])
    _chk(cu.cuLaunchKernel(f, (nthreads + 255) // 256, 1, 1, 256, 1, 1, 0, stream, args, None), "launch")


class Batch:
    """batch 個の種の作業場所。種ごとに年齢が違い、決着したものから入れ替える。"""

    def __init__(self, kern, batch, H=512, chunk=16, pmax=480, win=8, tmax=4096):
        self.k, self.batch, self.H, self.chunk, self.pmax, self.win, self.tmax = kern, batch, H, chunk, pmax, win, tmax
        self.per = kern.nx * kern.ny
        self.nwords = batch * self.per; self.nbytes = self.nwords * kern.wsize
        self.stream = C.c_void_p(); _chk(cu.cuStreamCreate(C.byref(self.stream), 1), "cuStreamCreate")
        self.work = [_alloc(self.nbytes), _alloc(self.nbytes)]
        self.init = _alloc(self.nbytes)
        self.dhist, self.dkhist = _alloc(batch * H * 4), _alloc(batch * H * 4)
        self.dbg = _alloc(batch * 4)
        self.dstatus, self.dinfo = _alloc(batch * 4), _alloc(batch * 4)
        self.dmeta = _alloc(batch * 4)
        self.dslots, self.dids = _alloc(batch * 4), _alloc(batch * 4)
        self.hstatus = _host(batch, C.c_int32); self.hinfo = _host(batch, C.c_int32)
        self.hmeta = _host(batch * 4, C.c_uint8).reshape(batch, 4)
        self.hslots = _host(batch, C.c_int32); self.hids = _host(batch, C.c_uint32)
        self.ddesc = _alloc(batch * 8 * 4); self.hdesc = _host(batch * 8, C.c_int32).reshape(batch, 8)
        self.dcl = self.dcloff = None
        self.track = False                          # acc で消えた数の合計などを記録するか
        self.dktot, self.dkfirst, self.dlast = _alloc(batch * 4), _alloc(batch * 4), _alloc(batch * 4)
        self.hktot = _host(batch, C.c_int32); self.hkfirst = _host(batch, C.c_int32); self.hlast = _host(batch, C.c_uint32)
        self.gen = 0
        self.birth = np.zeros(batch, np.int64)     # 種を入れた世代（ホスト側の控え）
        self.ids = np.zeros(batch, np.uint64)
        self.reset()

    def reset(self):
        st = self.stream
        _chk(cu.cuMemsetD32Async(self.dhist.value, 0, self.batch * self.H, st), "memset")
        _chk(cu.cuMemsetD32Async(self.dkhist.value, 0, self.batch * self.H, st), "memset")
        self.gen = 0

    def set_kernels(self, kern):
        assert (kern.nx, kern.ny, kern.zb) == (self.k.nx, self.k.ny, self.k.zb)
        self.k = kern
        self.reset()

    def refill(self, slots, ids, salt):
        """slots の場所に、番号 ids の新しい種を入れる"""
        n = len(slots)
        if n == 0:
            return
        # hslots などはページ固定のメモリで、送り出しは非同期。前の送り出しが済む前に書き換えないよう、先に待つ
        _chk(cu.cuStreamSynchronize(self.stream), "sync")
        self.hslots[:n] = slots; self.hids[:n] = ids
        st = self.stream
        _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(self.dslots.value, self.hslots.ctypes.data, n * 4, st), "HtoD slots")
        _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(self.dids.value, self.hids.ctypes.data, n * 4, st), "HtoD ids")
        _launch(self.k.fn["seed"], n * self.per, st, self.work[0], self.init, self.dmeta, self.dslots, self.dids,
                C.c_int(n), C.c_uint(salt & 0xFFFFFFFF), self.dbg, C.c_int(self.gen), self.dktot, self.dkfirst)
        self.birth[slots] = self.gen; self.ids[slots] = ids

    def set_lists(self, lists):
        """部品のセルの一覧（[[(x, y, z), ...], ...]、座標は 0〜255）を GPU に置く。place() はこの番号で部品を指す"""
        off = np.zeros(len(lists) + 1, np.int32); flat = []
        for i, cells in enumerate(lists):
            a = np.asarray(cells, np.int32).reshape(-1, 3)
            assert a.size == 0 or (a.min() >= 0 and a.max() < 256)
            flat.append(a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16))
            off[i + 1] = off[i] + len(a)
        flat = np.ascontiguousarray(np.concatenate(flat + [np.zeros(1, np.int32)]).astype(np.int32))
        for d in (self.dcl, self.dcloff):
            if d is not None:
                cu.cuMemFree_v2(d)
        self.dcl, self.dcloff = _alloc(flat.nbytes), _alloc(off.nbytes)
        st = self.stream
        _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(self.dcl.value, flat.ctypes.data, flat.nbytes, st), "HtoD cl")
        _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(self.dcloff.value, off.ctypes.data, off.nbytes, st), "HtoD cloff")
        _chk(cu.cuStreamSynchronize(st), "sync")

    def place(self, slots, desc, ids=None):
        """slots の場所に、部品を組み合わせた種を入れる。desc: (n, 8) の int（(一覧の番号, dx, dy, dz) × 2、番号 -1 は使わない）"""
        n = len(slots)
        if n == 0:
            return
        # 1 回の区切りで 2 度呼ばれる（種が尽きかけて、本物の種と空を分けて入れる）と、1 度目の送り出しが済む前に
        # hslots・hdesc を書き換えてしまい、種の入らない場所ができていた。先に待つ
        _chk(cu.cuStreamSynchronize(self.stream), "sync")
        self.hslots[:n] = slots; self.hdesc[:n] = desc
        st = self.stream
        _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(self.dslots.value, self.hslots.ctypes.data, n * 4, st), "HtoD slots")
        _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(self.ddesc.value, self.hdesc.ctypes.data, n * 32, st), "HtoD desc")
        _launch(self.k.fn["place"], n * self.per, st, self.work[0], self.init, self.dmeta, self.dslots, self.ddesc,
                C.c_int(n), self.dcl, self.dcloff, self.dbg, C.c_int(self.gen), self.dktot, self.dkfirst)
        self.birth[slots] = self.gen
        if ids is not None:
            self.ids[slots] = ids

    def load(self, idx, cells):
        """idx 番目に、指定した状態（(NX,NY,ZB) の 0/1）を入れる（確認用・候補の再確認用）"""
        w = np.ascontiguousarray(self.k.pack(np.asarray(cells)))
        off = idx * self.per * self.k.wsize
        for buf in (self.work[0], self.init):
            _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(buf.value + off, w.ctypes.data, w.nbytes, self.stream), "HtoD")
        g = np.array([self.gen], np.int32)
        _chk(gpu3d.cu.cuMemcpyHtoDAsync_v2(self.dbg.value + idx * 4, g.ctypes.data, 4, self.stream), "HtoD")
        _chk(cu.cuStreamSynchronize(self.stream), "sync")
        self.birth[idx] = self.gen

    def run_chunk(self):
        """chunk 世代進めて、決着を調べ、結果をホストへ送る（非同期）"""
        st = self.stream; nw = C.c_int(self.nwords); H = C.c_int(self.H)
        for _ in range(self.chunk):
            _launch(self.k.fn["step"], self.nwords, st, self.work[0], self.work[1], nw, self.dhist, self.dkhist,
                    C.c_int(self.gen % self.H), H, C.c_int(self.batch))
            self.work.reverse(); self.gen += 1
        _launch(self.k.fn["check"], self.batch, st, self.dhist, self.dkhist, self.dbg, C.c_int(self.gen), H,
                C.c_int(self.batch), C.c_int(self.pmax), C.c_int(self.win), C.c_int(self.tmax), self.dstatus, self.dinfo)
        _chk(gpu3d.cu.cuMemcpyDtoHAsync_v2(self.hstatus.ctypes.data, self.dstatus.value, self.batch * 4, st), "DtoH")
        _chk(gpu3d.cu.cuMemcpyDtoHAsync_v2(self.hinfo.ctypes.data, self.dinfo.value, self.batch * 4, st), "DtoH")
        _chk(gpu3d.cu.cuMemcpyDtoHAsync_v2(self.hmeta.ctypes.data, self.dmeta.value, self.batch * 4, st), "DtoH")
        if self.track:
            _launch(self.k.fn["acc"], self.batch, st, self.dhist, self.dkhist, self.dbg, C.c_int(self.gen), C.c_int(self.chunk),
                    H, C.c_int(self.batch), self.dktot, self.dkfirst, self.dlast)
            for h, d in ((self.hktot, self.dktot), (self.hkfirst, self.dkfirst), (self.hlast, self.dlast)):
                _chk(gpu3d.cu.cuMemcpyDtoHAsync_v2(h.ctypes.data, d.value, self.batch * 4, st), "DtoH")

    def wait(self):
        _chk(cu.cuStreamSynchronize(self.stream), "sync")
        return self.hstatus.copy(), self.hinfo.copy(), self.hmeta.copy()

    def tracked(self):
        """track = True のとき、wait() のあとに呼ぶ: (消えた数の合計, 最初に消えた年齢（なければ -1）, 最後のハッシュ)"""
        return self.hktot.copy(), self.hkfirst.copy(), self.hlast.copy()

    def initial(self, idx):
        """idx 番目の種の初期状態（(NX,NY,ZB) の 0/1）。wait() のあと、refill() の前に呼ぶ"""
        out = np.empty((self.k.nx, self.k.ny), self.k.dtype)
        _chk(cu.cuMemcpyDtoH_v2(out.ctypes.data, self.init.value + idx * self.per * self.k.wsize, self.per * self.k.wsize), "DtoH")
        return self.k.unpack(out)

    def current(self):
        """今の状態をすべて返す（確認用。遅い）"""
        _chk(cu.cuStreamSynchronize(self.stream), "sync")
        out = np.empty((self.batch, self.k.nx, self.k.ny), self.k.dtype)
        _chk(cu.cuMemcpyDtoH_v2(out.ctypes.data, self.work[0].value, self.nbytes), "DtoH")
        return self.k.unpack(out)

    def history(self):
        """hist, khist を（種, 世代の輪）の形で返す（確認用）。世代 g は列 g % H"""
        _chk(cu.cuStreamSynchronize(self.stream), "sync")
        h = np.empty(self.batch * self.H, np.uint32); k = np.empty(self.batch * self.H, np.uint32)
        _chk(cu.cuMemcpyDtoH_v2(h.ctypes.data, self.dhist.value, h.nbytes), "DtoH")
        _chk(cu.cuMemcpyDtoH_v2(k.ctypes.data, self.dkhist.value, k.nbytes), "DtoH")
        return h.reshape(self.H, self.batch).T.copy(), k.reshape(self.H, self.batch).T.copy()

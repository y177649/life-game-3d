"""NVIDIA 純正DLL（nvcuda / nvrtc）を ctypes で直接呼ぶ、3Dライフゲームの GPU 計算（ビット詰め版）

盤面は 32×32×32。z方向の32セルを1つの uint32 に詰める（ビット z がセル z）。
1スレッドが1本の列（32セル）をまとめて計算する。
"""
import ctypes as C
import glob
import os

import numpy as np

_site = os.path.join(os.path.dirname(np.__file__), "..", "nvidia", "cuda_nvrtc", "bin")
_nvrtc_path = [p for p in glob.glob(os.path.join(_site, "nvrtc64_*.dll")) if ".alt." not in p][0]
for _b in glob.glob(os.path.join(_site, "nvrtc-builtins64_*.dll")):
    C.WinDLL(_b)  # nvrtc が内部で探す部品を先に読み込んでおく
cu = C.WinDLL("nvcuda.dll")
nvrtc = C.WinDLL(_nvrtc_path)

KERNEL = r'''
__device__ __forceinline__ void add1(unsigned &c0, unsigned &c1, unsigned &c2, unsigned &c3, unsigned &c4, unsigned x) {
    unsigned k = c0 & x; c0 ^= x;
    unsigned k2 = c1 & k; c1 ^= k;
    k = c2 & k2; c2 ^= k2;
    k2 = c3 & k; c3 ^= k;
    c4 ^= k2;
}
__device__ __forceinline__ unsigned eq(unsigned c0, unsigned c1, unsigned c2, unsigned c3, unsigned c4, int t) {
    return ((t & 1) ? c0 : ~c0) & ((t & 2) ? c1 : ~c1) & ((t & 4) ? c2 : ~c2)
         & ((t & 8) ? c3 : ~c3) & ((t & 16) ? c4 : ~c4);
}
extern "C" __global__ void step(const unsigned* __restrict__ a, unsigned* __restrict__ b,
                                unsigned birth, unsigned survive, int nwords)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nwords) return;
    int y = i & 31, x = (i >> 5) & 31, base = i & ~1023;
    unsigned c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0;   // 5ビットの数を32レーン分（自分を含む27個の合計）
    #pragma unroll
    for (int dx = -1; dx <= 1; dx++) {
        #pragma unroll
        for (int dy = -1; dy <= 1; dy++) {
            unsigned w = a[base + (((x + dx) & 31) << 5) + ((y + dy) & 31)];
            add1(c0, c1, c2, c3, c4, w);
            add1(c0, c1, c2, c3, c4, (w << 1) | (w >> 31));
            add1(c0, c1, c2, c3, c4, (w >> 1) | (w << 31));
        }
    }
    unsigned me = a[i], born = 0, stay = 0;
    #pragma unroll
    for (int t = 0; t <= 26; t++) {
        if ((birth >> t) & 1) born |= eq(c0, c1, c2, c3, c4, t);        // 死: 合計 = 隣の数
        if ((survive >> t) & 1) stay |= eq(c0, c1, c2, c3, c4, t + 1);  // 生: 合計 = 隣の数 + 1
    }
    b[i] = (me & stay) | (~me & born);
}

// ---- 対称な種づくり（GPU） ----
__device__ __forceinline__ unsigned hsh(unsigned x) {     // 32ビットの混ぜ合わせ（乱数の代わり）
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}
__device__ __forceinline__ int cellR(unsigned key, float dens, int sx, int sy, int sz, int i, int j, int k) {
    if (i < 0 || j < 0 || k < 0 || i >= sx || j >= sy || k >= sz) return 0;
    unsigned h = hsh(key ^ hsh((unsigned)(i * 100 + j * 10 + k) + 0x9e3779b9U));
    return (float)(h >> 8) * (1.0f / 16777216.0f) < dens;
}
extern "C" __global__ void seed(unsigned* __restrict__ w, unsigned char* __restrict__ symout,
                                unsigned seed, int nwords)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nwords) return;
    int b = t >> 10, X = (t >> 5) & 31, Y = t & 31;
    unsigned key = hsh(seed * 0x9e3779b9U + (unsigned)b * 0x85ebca6bU + 1U);
    unsigned p1 = hsh(key + 11), p2 = hsh(key + 22);
    float dens = 0.2f + 0.4f * (float)(p1 >> 8) * (1.0f / 16777216.0f);
    int sx = 4 + (int)(p2 % 5U), sy = 4 + (int)((p2 / 5U) % 7U), sz = 4 + (int)((p2 / 35U) % 7U);
    int sym = (int)((p2 / 245U) % 7U);
    if (X == 0 && Y == 0) symout[b] = (unsigned char)sym;
    // 対称の種類ごとのキャンバスの大きさ（CPU版 soups と同じ）
    int cx = (sym == 0 || sym == 5) ? 8 : 16;
    int cy = (sym == 2 || sym == 3) ? 20 : 10;
    int cz = (sym == 3) ? 20 : 10;
    int ox = (32 - cx) / 2, oy = (32 - cy) / 2, oz = (32 - cz) / 2;
    int x = X - ox, y = Y - oy;
    unsigned word = 0;
    if (x >= 0 && x < cx && y >= 0 && y < cy) {
        for (int z = 0; z < cz; z++) {
            int i = x, j = y, k = z, v;
            if (sym == 1 || sym == 2 || sym == 3 || sym == 6) i = (x < 8) ? 7 - x : x - 8;
            if (sym == 2 || sym == 3) j = (y < 10) ? 9 - y : y - 10;
            if (sym == 3) k = (z < 10) ? 9 - z : z - 10;
            if (sym == 4) { if (x < 8) { i = 7 - x; j = 9 - y; } else { i = x - 8; } }
            v = cellR(key, dens, sx, sy, sz, i, j, k);
            if (sym == 5 || sym == 6) v |= cellR(key, dens, sx, sy, sz, i, k, j);   // y=z の対角鏡映
            if (v) word |= 1U << (z + oz);
        }
    }
    w[t] = word;
}
'''


def _chk(r, what):
    if r != 0:
        raise RuntimeError(f"{what} failed: {r}")


def pack(cs):
    """(B,32,32,32) → (B,32,32) uint32"""
    return np.packbits(cs.astype(np.uint8), axis=-1, bitorder="little").view(np.uint32).reshape(cs.shape[:-1])


def unpack(ws):
    return np.unpackbits(ws.view(np.uint8).reshape(ws.shape + (4,)), axis=-1, bitorder="little").astype(np.int8)


class GPU:
    def __init__(self):
        _chk(cu.cuInit(0), "cuInit")
        dev = C.c_int(); _chk(cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
        major, minor = C.c_int(), C.c_int()
        cu.cuDeviceGetAttribute(C.byref(major), 75, dev); cu.cuDeviceGetAttribute(C.byref(minor), 76, dev)
        self.ctx = C.c_void_p(); _chk(cu.cuCtxCreate_v2(C.byref(self.ctx), 4, dev), "cuCtxCreate")  # 4 = 待つ間CPUを休ませる
        prog = C.c_void_p()
        _chk(nvrtc.nvrtcCreateProgram(C.byref(prog), KERNEL.encode(), b"k.cu", 0, None, None), "nvrtcCreate")
        opts = (C.c_char_p * 1)(f"--gpu-architecture=sm_{major.value}{minor.value}".encode())
        if nvrtc.nvrtcCompileProgram(prog, 1, opts) != 0:
            n = C.c_size_t(); nvrtc.nvrtcGetProgramLogSize(prog, C.byref(n))
            log = C.create_string_buffer(n.value); nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode())
        n = C.c_size_t(); nvrtc.nvrtcGetCUBINSize(prog, C.byref(n))
        cubin = C.create_string_buffer(n.value); nvrtc.nvrtcGetCUBIN(prog, cubin)  # 機械語（cubin）
        self.mod = C.c_void_p(); _chk(cu.cuModuleLoadData(C.byref(self.mod), cubin), "cuModuleLoadData")
        self.fn = C.c_void_p(); _chk(cu.cuModuleGetFunction(C.byref(self.fn), self.mod, b"step"), "getFunction")
        self.fn_seed = C.c_void_p(); _chk(cu.cuModuleGetFunction(C.byref(self.fn_seed), self.mod, b"seed"), "getFunction")
        self.bufs = None

    def alloc(self, batch):
        if self.bufs:
            for b in self.bufs:
                cu.cuMemFree_v2(b)
        self.nwords = batch * 1024
        self.bufs = [C.c_uint64(), C.c_uint64()]
        for b in self.bufs:
            _chk(cu.cuMemAlloc_v2(C.byref(b), C.c_size_t(self.nwords * 4)), "cuMemAlloc")
        self.batch = batch

    def upload(self, ws):
        a = np.ascontiguousarray(ws, dtype=np.uint32)
        _chk(cu.cuMemcpyHtoD_v2(self.bufs[0], a.ctypes.data_as(C.c_void_p), C.c_size_t(self.nwords * 4)), "HtoD")

    def download(self):
        out = np.empty((self.batch, 32, 32), np.uint32)
        _chk(cu.cuMemcpyDtoH_v2(out.ctypes.data_as(C.c_void_p), self.bufs[0], C.c_size_t(self.nwords * 4)), "DtoH")
        return out

    def run(self, ngen, birth_mask, survive_mask):
        bm, sm, nw = C.c_uint(birth_mask), C.c_uint(survive_mask), C.c_int(self.nwords)
        threads = 256; blocks = (self.nwords + threads - 1) // threads
        for _ in range(ngen):
            args = (C.c_void_p * 5)(C.cast(C.pointer(self.bufs[0]), C.c_void_p), C.cast(C.pointer(self.bufs[1]), C.c_void_p),
                                    C.cast(C.pointer(bm), C.c_void_p), C.cast(C.pointer(sm), C.c_void_p),
                                    C.cast(C.pointer(nw), C.c_void_p))
            _chk(cu.cuLaunchKernel(self.fn, blocks, 1, 1, threads, 1, 1, 0, None, args, None), "launch")
            self.bufs.reverse()
        _chk(cu.cuCtxSynchronize(), "sync")


def masks(rule):
    e, f = rule.split("/")
    b = sum(1 << int(v) for v in f.split(",") if v)
    s = sum(1 << int(v) for v in e.split(",") if v)
    return b, s


# ---- 非同期パイプライン用（ストリームを使い、GPUの計算とCPUの処理を重ねる） ----
cu.cuMemcpyHtoDAsync_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t, C.c_void_p]
cu.cuMemcpyDtoHAsync_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t, C.c_void_p]
cu.cuMemcpyDtoDAsync_v2.argtypes = [C.c_uint64, C.c_uint64, C.c_size_t, C.c_void_p]


class Slot:
    """1バッチ分の作業場所。種を受け取ると、指定世代の状態を全部ホストに返すまでの仕事を一気に予約する。"""

    def __init__(self, gpu, batch, snaps):
        self.g, self.batch, self.snaps = gpu, batch, list(snaps)  # 例: [100,124,150,174]
        self.nwords = batch * 1024; nbytes = self.nwords * 4; self.nbytes = nbytes
        self.stream = C.c_void_p(); _chk(cu.cuStreamCreate(C.byref(self.stream), 1), "cuStreamCreate")
        self.work = [C.c_uint64(), C.c_uint64()]
        self.dsnap = [C.c_uint64() for _ in self.snaps[:-1]]
        for b in self.work + self.dsnap:
            _chk(cu.cuMemAlloc_v2(C.byref(b), C.c_size_t(nbytes)), "cuMemAlloc")
        self.host = []
        for _ in range(len(self.snaps) + 1):   # 最後の1つはアップロード用
            p = C.c_void_p(); _chk(cu.cuMemAllocHost_v2(C.byref(p), C.c_size_t(nbytes)), "cuMemAllocHost")
            self.host.append(np.ctypeslib.as_array((C.c_uint32 * self.nwords).from_address(p.value)).reshape(batch, 32, 32))
        self.up = self.host.pop()
        self.dsym = C.c_uint64(); _chk(cu.cuMemAlloc_v2(C.byref(self.dsym), C.c_size_t(batch)), "cuMemAlloc")
        p = C.c_void_p(); _chk(cu.cuMemAllocHost_v2(C.byref(p), C.c_size_t(batch)), "cuMemAllocHost")
        self.hsym = np.ctypeslib.as_array((C.c_uint8 * batch).from_address(p.value))

    def _launch(self, ngen, bm, sm):
        nw = C.c_int(self.nwords); threads = 256; blocks = (self.nwords + threads - 1) // threads
        for _ in range(ngen):
            args = (C.c_void_p * 5)(C.cast(C.pointer(self.work[0]), C.c_void_p), C.cast(C.pointer(self.work[1]), C.c_void_p),
                                    C.cast(C.pointer(bm), C.c_void_p), C.cast(C.pointer(sm), C.c_void_p),
                                    C.cast(C.pointer(nw), C.c_void_p))
            _chk(cu.cuLaunchKernel(self.g.fn, blocks, 1, 1, threads, 1, 1, 0, self.stream, args, None), "launch")
            self.work.reverse()

    def enqueue(self, W, birth_mask, survive_mask, seed=None):
        """W を種として使う。W が None なら、GPU で seed から対称な種を作る。"""
        self.bm, self.sm = C.c_uint(birth_mask), C.c_uint(survive_mask)
        if W is None:
            self.sd, self.nw = C.c_uint(seed & 0xFFFFFFFF), C.c_int(self.nwords)
            args = (C.c_void_p * 4)(C.cast(C.pointer(self.work[0]), C.c_void_p), C.cast(C.pointer(self.dsym), C.c_void_p),
                                    C.cast(C.pointer(self.sd), C.c_void_p), C.cast(C.pointer(self.nw), C.c_void_p))
            _chk(cu.cuLaunchKernel(self.g.fn_seed, (self.nwords + 255) // 256, 1, 1, 256, 1, 1, 0, self.stream, args, None), "seed")
            _chk(cu.cuMemcpyDtoHAsync_v2(self.hsym.ctypes.data, self.dsym.value, self.batch, self.stream), "DtoH sym")
        else:
            self.up[...] = W
            _chk(cu.cuMemcpyHtoDAsync_v2(self.work[0].value, self.up.ctypes.data, self.nbytes, self.stream), "HtoD")
        gen = 0
        for k, s in enumerate(self.snaps):
            self._launch(s - gen, self.bm, self.sm); gen = s
            src = self.work[0].value
            if k < len(self.dsnap):   # 途中の状態はGPU内で退避してから、まとめてホストへ
                _chk(cu.cuMemcpyDtoDAsync_v2(self.dsnap[k].value, src, self.nbytes, self.stream), "DtoD")
        for k in range(len(self.snaps)):
            src = self.dsnap[k].value if k < len(self.dsnap) else self.work[0].value
            _chk(cu.cuMemcpyDtoHAsync_v2(self.host[k].ctypes.data, src, self.nbytes, self.stream), "DtoH")

    def wait(self):
        _chk(cu.cuStreamSynchronize(self.stream), "sync")
        return self.host

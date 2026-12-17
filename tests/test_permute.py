#!/usr/bin/env python3
"""EXPERIMENTAL imd_permute_chunk (docs/NOTES-PERMUTE.md) on the GPU, bit for bit against NumPy.

    IMMERDINK_LIB=build/libimmerdink.so python3 -m pytest tests/test_permute.py
    IMMERDINK_LIB=build/libimmerdink.so python3 tests/test_permute.py --time     (bandwidth, 1 GB)

All data are random 64-bit patterns (NaN payloads included) and are compared as integers: the call
copies bits. Whole buffers are compared, so a write outside the chunk's place is an error.
"""

import ctypes as C
import dataclasses
import itertools
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_python_device import Cuda, same_bits  # noqa: E402  (puts python/ on the path)
import immerdink as imd  # noqa: E402
from immerdink import _capi  # noqa: E402

OK, INVALID, NOT_SUPPORTED, ALIASING, MISALIGNED = 0, 1, 2, 3, 5
I64P = C.POINTER(C.c_int64)


Tensor, Chunk = _capi.Tensor, _capi.Piece     # imd_tensor_t, imd_piece_t


class Layout(C.Structure):
    _fields_ = [("struct_size", C.c_uint32), ("modes", C.c_int32), ("elements", C.c_int64),
                ("src_lo", C.c_int64), ("src_hi", C.c_int64), ("dst_lo", C.c_int64), ("dst_hi", C.c_int64)]


def i64(v):
    return (C.c_int64 * max(len(v), 1))(*[int(x) for x in v])


def tensor(ext, stride, label=None):
    return Tensor(len(ext), i64(ext), i64(stride), None if label is None else (C.c_int32 * len(label))(*label))


def chunk(start, ext, stride):
    return Chunk(C.sizeof(Chunk), len(ext), i64(start), i64(ext), i64(stride))


@pytest.fixture(scope="session")
def lib():
    return load()


def load():
    x = C.CDLL(os.environ["IMMERDINK_LIB"])
    x.imd_permute_chunk.argtypes = [C.POINTER(Tensor), C.POINTER(Chunk), C.c_void_p, C.c_void_p, C.c_void_p]
    x.imd_permute_chunk_layout.argtypes = [C.POINTER(Tensor), C.POINTER(Chunk), C.POINTER(Layout)]
    return x


@pytest.fixture
def cuda():
    c = Cuda()
    yield c
    c.free_all()


def bits(rng, n):
    return rng.integers(0, 2**64, int(n), dtype=np.uint64)


def strides(rng, ext, plain=False):
    """Element strides in a random mode order, with random gaps and signs unless `plain`."""
    out, step = [0] * len(ext), 1
    for d in rng.permutation(len(ext)):
        if not plain and rng.random() < 0.3:
            step += int(rng.integers(1, 4))
        out[d] = step if plain or rng.random() < 0.75 else -step
        step *= ext[d]
    return out


def span(ext, stride):
    """Lowest and highest offset of a non-empty block."""
    s = [st * (e - 1) for e, st in zip(ext, stride)]
    return sum(x for x in s if x < 0), sum(x for x in s if x > 0)


def view(buf, base, ext, stride):
    return np.lib.stride_tricks.as_strided(buf[base:], ext, [8 * s for s in stride])


def cuts(rng, e):
    """A random partition of range(e) into (start, length)."""
    k = int(rng.integers(0, min(3, e - 1) + 1))
    at = [0, *sorted(rng.choice(np.arange(1, e), k, replace=False).tolist()), e] if k else [0, e]
    return [(a, b - a) for a, b in zip(at, at[1:])]


def run_case(lib, cuda, rng, ext, plain=False, drop=False):
    """Fill a destination chunk by chunk in random order; `drop` leaves one chunk out."""
    T = bits(rng, math.prod(ext)).reshape(ext)
    ds = strides(rng, ext, plain)
    lo, hi = span(ext, ds)
    want = bits(rng, hi - lo + 1 + 4)         # 2 guard elements on each side
    old, base = want.copy(), 2 - lo
    Y = cuda.malloc(want.nbytes)
    cuda.upload(Y, want)
    Wv, D = view(want, base, ext, ds), tensor(ext, ds)
    blocks = list(itertools.product(*[cuts(rng, e) for e in ext]))
    rng.shuffle(blocks)
    for n, b in enumerate(blocks):
        start, ce = [int(x[0]) for x in b], [int(x[1]) for x in b]
        if drop and n == 0 and len(blocks) > 1:
            continue
        cs = strides(rng, ce, plain)
        slo, shi = span(ce, cs)
        buf = bits(rng, shi - slo + 1)
        sel = tuple(slice(s, s + e) for s, e in zip(start, ce))
        view(buf, -slo, ce, cs)[...] = T[sel]
        X = cuda.malloc(buf.nbytes)
        cuda.upload(X, buf)
        c, lay = chunk(start, ce, cs), Layout(C.sizeof(Layout))
        assert lib.imd_permute_chunk_layout(D, c, lay) == OK
        dlo, dhi = span(ce, ds)
        off = sum(s * st for s, st in zip(start, ds))
        assert (lay.elements, lay.src_lo, lay.src_hi, lay.dst_lo, lay.dst_hi) == \
            (math.prod(ce), slo, shi, off + dlo, off + dhi)
        assert lib.imd_permute_chunk(D, c, X - 8 * slo, Y + 8 * base, None) == OK
        Wv[sel] = T[sel]
    got = np.empty_like(want)
    cuda.sync()
    cuda.download(got, Y)
    assert np.array_equal(got, want), (ext, ds)
    return old, got, len(blocks)


@pytest.mark.parametrize("seed", range(8))
def test_random(lib, cuda, seed):
    rng = np.random.default_rng(seed)
    for _ in range(30):
        rank = int(rng.integers(0, 8))
        top = {0: 1, 1: 5000, 2: 200, 3: 45, 4: 16}.get(rank, 7)
        ext = [int(x) for x in rng.integers(1, top + 1, rank)]
        run_case(lib, cuda, rng, ext, plain=bool(rng.integers(2)), drop=bool(rng.integers(2)))
        cuda.free_all()


@pytest.mark.parametrize("ext", [(2, 3000), (3000, 2), (33, 1025), (64, 64, 64), (1, 31, 1, 97), (2,) * 14])
def test_shapes(lib, cuda, ext):
    for seed in range(4):
        run_case(lib, cuda, np.random.default_rng(seed), list(ext), plain=seed % 2 == 0)


@pytest.mark.parametrize("perm", list(itertools.permutations(range(3))) + [(3, 1, 0, 2), (1, 3, 2, 0)])
def test_transpose(lib, cuda, perm):
    """The whole tensor as one chunk = numpy.transpose, both sides contiguous."""
    ext = (37, 50, 41, 6)[:len(perm)]
    T = bits(np.random.default_rng(1), math.prod(ext)).reshape(ext)
    want = np.ascontiguousarray(T.transpose(perm))
    ds = [0] * len(ext)
    for pos, d in enumerate(perm):
        ds[d] = want.strides[pos] // 8
    X, Y = cuda.malloc(T.nbytes), cuda.malloc(T.nbytes)
    cuda.upload(X, T)
    assert lib.imd_permute_chunk(tensor(ext, ds), chunk([0] * len(ext), ext, [s // 8 for s in T.strides]),
                                 X, Y, None) == OK
    cuda.sync()
    got = np.empty_like(want)
    cuda.download(got, Y)
    assert np.array_equal(got, want)


def test_streamed(lib, cuda):
    """A(a b c) stays on the host and arrives in blocks of b, an inner index of both layouts, through
    two buffers: copies on one stream, permutes on another, ordered by events. Y = (c a b)."""
    ext, nb = (40, 61, 70), 8
    T = bits(np.random.default_rng(5), math.prod(ext)).reshape(ext)
    want = np.ascontiguousarray(T.transpose(2, 0, 1))
    D = tensor(ext, (want.strides[1] // 8, want.strides[2] // 8, want.strides[0] // 8))
    Y = cuda.malloc(want.nbytes)
    copy, work = cuda.stream(), cuda.stream()
    bufs = [cuda.malloc(8 * ext[0] * nb * ext[2]) for _ in range(2)]
    ev = [C.c_void_p() for _ in range(4)]     # filled[2], freed[2]
    for e in ev:
        cuda.ok(cuda.rt.cudaEventCreate(C.byref(e)), "cudaEventCreate")
    shim = os.environ.get("IMMERDINK_SHIM")
    count = C.CDLL(shim).imd_shim_alloc_count if shim else (lambda: 0)
    keep, n0 = [], count()
    for n, b0 in enumerate(range(0, ext[1], nb)):
        s, block = n % 2, np.ascontiguousarray(T[:, b0:b0 + nb, :])
        keep.append(block)
        cuda.ok(cuda.rt.cudaStreamWaitEvent(copy, ev[2 + s], 0), "wait")    # never recorded: no wait
        cuda.ok(cuda.rt.cudaMemcpyAsync(bufs[s], block.ctypes.data, block.nbytes, cuda.H2D, copy), "copy")
        cuda.ok(cuda.rt.cudaEventRecord(ev[s], copy), "record")
        cuda.ok(cuda.rt.cudaStreamWaitEvent(work, ev[s], 0), "wait")
        c = chunk((0, b0, 0), block.shape, [x // 8 for x in block.strides])
        assert lib.imd_permute_chunk(D, c, bufs[s], Y, work) == OK
        cuda.ok(cuda.rt.cudaEventRecord(ev[2 + s], work), "record")
    assert count() == n0, "the call allocated device memory"
    cuda.sync()
    got = np.empty_like(want)
    cuda.download(got, Y)
    assert np.array_equal(got, want)
    for e in ev:
        cuda.rt.cudaEventDestroy(e)
    for s in (copy, work):
        cuda.rt.cudaStreamDestroy(s)


@pytest.mark.parametrize("N", [8, 14])
def test_streamed_encode(lib, cuda, N):
    """Chunks that cut the contracted indices (docs/NOTES-82.md, "Chunks that are not complete rows"):
    V(a c b d) stays on the host and arrives in groups of b. The chunks of a group cut a, c and d at
    random, in random index orders. They are permuted into one staging block of complete rows, which is
    then encoded and reused. V t2 -> R from the pack alone has the bits of the ordinary call. One chunk
    left out makes exactly the outputs of its rows NaN. Groups in a random index order that hold complete
    rows need no staging."""
    rng = np.random.default_rng(N)
    spec, ext, nb = "acbd,ijcd->abij", dict(a=24, b=45, c=20, d=33, i=5, j=7), 6
    V, T2 = (rng.standard_normal([ext[x] for x in lab]) * np.exp2(rng.integers(-30, 30, [ext[x] for x in lab]))
             for lab in ("acbd", "ijcd"))
    lay = [imd.Layout([ext[x] for x in lab]) for lab in ("acbd", "ijcd", "abij")]
    ps = imd.pack_spec(spec, *lay, operand=0, N=N)
    ps = dataclasses.replace(ps, rows=(ord("a"), ord("b")))      # b slowest: a group of b is a run of rows
    pk = imd.Pack(ps)
    na, nc, nd = ext["a"], ext["c"], ext["d"]
    P, t2, R = cuda.malloc(pk.pack_bytes), cuda.malloc(T2.nbytes), cuda.malloc(8 * math.prod(lay[2].shape))
    cuda.upload(t2, T2)
    T, C_ = imd.DeviceArray(t2, lay[1].shape), imd.DeviceArray(R, lay[2].shape)
    copy, work = cuda.stream(), cuda.stream()
    group_bytes = 8 * na * nc * nb * nd
    bufs, staging = [cuda.malloc(group_bytes) for _ in range(2)], cuda.malloc(group_bytes)
    ws = (cuda.malloc(pk.workspace_bytes), pk.workspace_bytes)
    used, keep = [], []

    def down():
        cuda.sync()
        out = np.empty(lay[2].shape)
        cuda.download(out, R)
        return out

    def arrive(box):
        """Send a box of V in a random dense index order; its buffer and element strides."""
        x = bufs[len(used) % 2]
        ce = [s.stop - s.start for s in box]
        st = strides(rng, ce, plain=True)
        block = np.empty(math.prod(ce))
        view(block, 0, ce, st)[...] = V[box]
        keep.append(block)
        cuda.after(copy, work)                  # the buffer is free once its last chunk has been read
        used.append(x)
        cuda.upload_async(x, block, copy)
        cuda.after(work, copy)
        return x, ce, st

    def fill(out, skip=None):
        """skip: (group, chunk) that never arrives. Returns the (a, b) ranges of that chunk."""
        hole = None
        pk.begin(out, stream=work)
        for g, b0 in enumerate(range(0, ext["b"], nb)):
            n = min(nb, ext["b"] - b0)
            se, ss = (na, nc, n, nd), (n * nc * nd, nd, nc * nd, 1)          # staging (a b c d), d contiguous
            cuda.memset_async(staging, 0xFF, group_bytes, work)
            boxes = list(itertools.product([(0, 10), (10, na - 10)], [(0, 7), (7, 9), (16, nc - 16)], [(0, 20), (20, nd - 20)]))
            rng.shuffle(boxes)
            for m, ((a, ea), (c, ec), (d, ed)) in enumerate(boxes):
                if (g, m) == skip:
                    hole = slice(a, a + ea), slice(b0, b0 + n)
                    continue
                x, ce, st = arrive((slice(a, a + ea), slice(c, c + ec), slice(b0, b0 + n), slice(d, d + ed)))
                assert lib.imd_permute_chunk(tensor(se, ss), chunk((a, c, 0, d), ce, st), x, staging, work) == OK
            pk.pack_piece(imd.DeviceArray(staging, se, ss), out, (0, 0, b0, 0), workspace=ws, stream=work)
        return hole

    def fill_direct(out):
        pk.begin(out, stream=work)
        for b0 in range(0, ext["b"], nb):
            x, ce, st = arrive((slice(0, na), slice(0, nc), slice(b0, min(b0 + nb, ext["b"])), slice(0, nd)))
            pk.pack_piece(imd.DeviceArray(x, ce, st), out, (0, 0, b0, 0), workspace=ws, stream=work)

    with imd.Plan(spec, *lay, N=N, packs=(pk, None)) as plan:
        W = (cuda.malloc(plan.workspace_bytes), plan.workspace_bytes)
        buf = imd.PackedBuffer((P, pk.pack_bytes))

        def contract():
            plan.contract(None, T, C_, workspace=W, packed=(buf, None), stream=work)
            return down()

        fill(buf)
        got = contract()
        hole = fill(buf, skip=(2, 5))           # the record sees complete pieces: only the NaN shows the hole
        holes = contract()
        fill_direct(buf)
        direct = contract()
    v = cuda.malloc(V.nbytes)
    cuda.upload(v, V)
    with imd.Plan(spec, *lay, N=N) as plan:     # the ordinary call, with all of V in GPU memory
        plan.contract(imd.DeviceArray(v, V.shape), T, C_,
                      workspace=(cuda.malloc(plan.workspace_bytes), plan.workspace_bytes))
    want = down()
    assert np.isfinite(want).all() and np.abs(want).max() > 0
    same_bits(got.ravel(), want.ravel(), "through the staging block")
    same_bits(direct.ravel(), want.ravel(), "complete rows, encoded directly")
    gone = np.zeros(lay[2].shape, bool)
    gone[hole] = True
    assert 0 < gone.sum() < gone.size and np.isnan(holes[gone]).all(), "an output of the missing chunk is not NaN"
    same_bits(holes[~gone], want[~gone], "the other outputs")
    for s in (copy, work):
        cuda.rt.cudaStreamDestroy(s)


def test_late_chunk(lib, cuda):
    """What a late chunk does to a staging block that is reused (docs/NOTES-82.md, the table of mistakes), on one
    stream, and the strided copy that replaces the permute when the index order is already right.
    Delivered after its group was encoded and before the next NaN fill: only its own rows are NaN. Delivered a
    second time after the next group's chunk for the same place: the next group's rows are finite and wrong."""
    nb, na, nc, nj, n, N = 12, 6, 50, 3, 4, 8                    # groups of n values of b
    rng = np.random.default_rng(11)
    X, T = rng.standard_normal((nb, na, nc)), rng.standard_normal((nc, nj))
    spec, lay = "bac,cj->baj", [imd.Layout(s) for s in (X.shape, T.shape, (nb, na, nj))]
    ps = dataclasses.replace(imd.pack_spec(spec, *lay, operand=0, N=N), rows=(ord("a"), ord("b")))
    pk = imd.Pack(ps)
    dX, dT, R = cuda.malloc(X.nbytes), cuda.malloc(T.nbytes), cuda.malloc(8 * nb * na * nj)
    cuda.upload(dX, X)
    cuda.upload(dT, T)
    T_, C_ = imd.DeviceArray(dT, T.shape), imd.DeviceArray(R, lay[2].shape)
    size = 8 * n * na * nc
    staging, x = cuda.malloc(size), cuda.malloc(size)
    buf = imd.PackedBuffer((cuda.malloc(pk.pack_bytes), pk.pack_bytes))
    ws = (cuda.malloc(pk.workspace_bytes), pk.workspace_bytes)
    block = (n, na, nc), (na * nc, nc, 1)                        # the staging block, c contiguous
    boxes = [(a, ea, c, ec) for a, ea in ((0, 2), (2, 4)) for c, ec in ((0, 20), (20, 30))]

    def deliver(g, box, strided):
        a, ea, c, ec = box
        part = np.ascontiguousarray(X[g * n:(g + 1) * n, a:a + ea, c:c + ec])
        if strided:                             # whole range of a: one strided copy from the host
            cuda.ok(cuda.rt.cudaMemcpy2DAsync(staging + 8 * c, 8 * nc, part.ctypes.data, 8 * ec, 8 * ec, n * na,
                                              cuda.H2D, None), "cudaMemcpy2DAsync")
        else:
            cuda.upload(x, part)
            assert lib.imd_permute_chunk(tensor(*block), chunk((0, a, c), part.shape, (ea * ec, ec, 1)),
                                         x, staging, None) == OK
        cuda.sync()

    def run(how="in time"):
        """The chunk in question is boxes[1] of group 1."""
        strided = how == "strided"
        parts = [(0, na, 0, 20), (0, na, 20, 30)] if strided else boxes
        pk.begin(buf)
        for g in range(nb // n):
            cuda.memset_async(staging, 0xFF, size, None)
            for m, box in enumerate(parts):
                if not (how == "late" and (g, m) == (1, 1)):
                    deliver(g, box, strided)
            if how == "twice" and g == 2:
                deliver(1, boxes[1], False)
            pk.pack_piece(imd.DeviceArray(staging, *block), buf, (g * n, 0, 0), workspace=ws)
            if how == "late" and g == 1:
                deliver(1, boxes[1], False)
        plan.contract(None, T_, C_, workspace=W, packed=(buf, None))
        return down()

    def down():
        cuda.sync()
        out = np.empty(lay[2].shape)
        cuda.download(out, R)
        return out

    with imd.Plan(spec, *lay, N=N, packs=(pk, None)) as plan, imd.Plan(spec, *lay, N=N) as ordinary:
        W = max(plan.workspace_bytes, ordinary.workspace_bytes)
        W = (cuda.malloc(W), W)
        ordinary.contract(imd.DeviceArray(dX, X.shape), T_, C_, workspace=W)
        want = down()
        res = {how: run(how) for how in ("in time", "strided", "late", "twice")}
    assert np.isfinite(want).all()
    same_bits(res["in time"].ravel(), want.ravel(), "every chunk in time")
    same_bits(res["strided"].ravel(), want.ravel(), "strided copies into the staging block")
    for how, g in (("late", 1), ("twice", 2)):
        hit = np.zeros(want.shape, bool)
        hit[g * n:(g + 1) * n, 0:2] = True      # boxes[1] has a = 0, 1
        same_bits(res[how][~hit], want[~hit], f"{how}: the other outputs")
        if how == "late":
            assert np.isnan(res[how][hit]).all()
        else:
            assert np.isfinite(res[how][hit]).all() and not (res[how][hit] == want[hit]).any()


def test_64bit(lib, cuda):
    """Offsets beyond 2^31 elements: the layout query, and the kernel on both sides if 17 GB are free."""
    ext, ds, start, ce = (2**20, 2**20, 8), (2**23, 8, 1), (2**20 - 3, 2**20 - 5, 2), (3, 5, 4)
    out = Layout(C.sizeof(Layout))
    assert lib.imd_permute_chunk_layout(tensor(ext, ds), chunk(start, ce, (20, 4, 1)), out) == OK
    lo = sum(s * d for s, d in zip(start, ds))
    assert (out.elements, out.src_lo, out.src_hi, out.dst_lo, out.dst_hi) == \
        (60, 0, 59, lo, lo + sum((e - 1) * d for e, d in zip(ce, ds)))
    far, n = 2**31 + 5, 70                      # two rows of n elements, `far` elements apart
    p = C.c_void_p()
    if cuda.rt.cudaMalloc(C.byref(p), 8 * (far + n)) != 0:
        pytest.skip("the layout query passed; the kernel case needs 17.2 GB of free GPU memory")
    Y = p.value
    cuda.live.append(Y)
    x, got = bits(np.random.default_rng(4), 2 * n).reshape(2, n), np.empty((2, n), np.uint64)
    X = cuda.malloc(x.nbytes)
    cuda.upload(X, x)
    assert lib.imd_permute_chunk(tensor((2, n), (far, 1)), chunk((0, 0), (2, n), (n, 1)), X, Y, None) == OK
    cuda.sync()
    for r in range(2):
        cuda.download(got[r], Y + 8 * far * r)
    assert np.array_equal(got, x)
    cuda.ok(cuda.rt.cudaMemset(X, 0, x.nbytes), "cudaMemset")
    assert lib.imd_permute_chunk(tensor((2, n), (1, 2)), chunk((0, 0), (2, n), (far, 1)), Y, X, None) == OK
    cuda.sync()
    back = np.empty((n, 2), np.uint64)
    cuda.download(back, X)
    assert np.array_equal(back, x.T)


def test_repeated_source(lib, cuda):
    """A chunk stride of 0 repeats one element."""
    x = bits(np.random.default_rng(2), 5)
    X, Y = cuda.malloc(x.nbytes), cuda.malloc(5 * 70 * 8)
    cuda.upload(X, x)
    assert lib.imd_permute_chunk(tensor((5, 70), (70, 1)), chunk((0, 0), (5, 70), (1, 0)), X, Y, None) == OK
    cuda.sync()
    got = np.empty((5, 70), np.uint64)
    cuda.download(got, Y)
    assert np.array_equal(got, np.repeat(x[:, None], 70, 1))


def test_statuses(lib, cuda):
    P, Q = cuda.malloc(8000), cuda.malloc(8000)
    call = lib.imd_permute_chunk
    D, c = tensor((4, 5), (5, 1)), chunk((0, 0), (4, 5), (1, 4))
    assert call(D, c, P, Q, None) == OK
    assert call(None, c, P, Q, None) == INVALID and call(D, None, P, Q, None) == INVALID
    assert call(D, c, None, Q, None) == INVALID and call(D, c, P, None, None) == INVALID
    assert call(D, chunk((0, 2), (4, 4), (1, 4)), P, Q, None) == INVALID            # past the end
    assert call(D, chunk((-1, 0), (1, 1), (1, 4)), P, Q, None) == INVALID
    assert call(D, chunk((0,), (4,), (1,)), P, Q, None) == INVALID                  # another rank
    assert call(tensor((4, 5), (4, 1)), c, P, Q, None) == INVALID                   # two elements, one address
    assert call(tensor((4, 5), (0, 1)), c, P, Q, None) == INVALID
    assert call(D, chunk((0, 0), (4, 5), (2**62, 1)), P, Q, None) == INVALID        # overflow
    assert call(tensor((4, 5), (5, 1), (7, 7)), c, P, Q, None) == NOT_SUPPORTED     # a label twice
    assert call(tensor((4, 5), (5, 1), (7, 8)), c, P, Q, None) == OK
    assert call(D, chunk((4, 0), (0, 5), (1, 4)), None, None, None) == OK           # empty
    assert call(D, c, P, P + 8, None) == ALIASING and call(D, c, P, P, None) == ALIASING
    assert call(D, c, P, P + 160, None) == OK                                       # just behind it
    assert call(D, c, P + 4, Q, None) == MISALIGNED and call(D, c, P, Q + 4, None) == MISALIGNED
    short = chunk((0, 0), (4, 5), (1, 4))
    short.struct_size = 8
    assert call(D, short, P, Q, None) == INVALID
    class Later(C.Structure):                   # a chunk struct with a field this library does not know
        _fields_ = [("now", Chunk), ("more", C.c_int64)]
    later = Later(chunk((0, 0), (4, 5), (1, 4)), 0)
    later.now.struct_size = C.sizeof(Later)
    for more, want in ((0, OK), (1, NOT_SUPPORTED)):
        later.more = more
        assert call(D, C.cast(C.byref(later), C.POINTER(Chunk)), P, Q, None) == want
    # 17 modes that cannot merge: refused; 16: accepted (layout only: no buffer of that size needed)
    for rank, want in ((17, NOT_SUPPORTED), (16, OK)):
        fwd = [2**d for d in range(rank)]
        lay = Layout(C.sizeof(Layout))
        assert lib.imd_permute_chunk_layout(tensor((2,) * rank, fwd), chunk((0,) * rank, (2,) * rank, fwd[::-1]),
                                            lay) == want
    assert lay.modes == 16
    cuda.sync()


def timing(nbytes=10**9, reps=7):
    """Median GPU-complete time of one call on `nbytes`, against a device-to-device copy."""
    import time
    lib, cuda = load(), Cuda()
    n2, n3 = 11180, 500
    X, Y = cuda.malloc(nbytes), cuda.malloc(nbytes)
    cuda.rt.cudaMemset(X, 1, nbytes)

    def bench(f):
        t = []
        for _ in range(reps):
            cuda.sync()
            t0 = time.perf_counter()
            assert f() == 0
            cuda.sync()
            t.append(time.perf_counter() - t0)
        return sorted(t)[reps // 2]

    def perm(ext, dst, src):
        D, c = tensor(ext, dst), chunk((0,) * len(ext), ext, src)
        return 8 * math.prod(ext), lambda: lib.imd_permute_chunk(D, c, X, Y, None)

    cases = {"device-to-device copy": (nbytes, lambda: cuda.rt.cudaMemcpy(Y, X, nbytes, 3)),
             "same order": perm((nbytes // 8,), (1,), (1,)),
             "matrix transpose": perm((n2, n2), (n2, 1), (1, n2)),
             "reversed 3 modes": perm((n3, n3, n3), (n3 * n3, n3, 1), (1, n3, n3 * n3))}
    ref = None
    for name, (b, f) in cases.items():
        rate = b / bench(f) / 1e9
        ref = ref or rate
        print(f"{name:24s} {b / 1e9:5.2f} GB  {rate:7.1f} GB/s moved  {rate / ref:5.2f} of the copy")
    cuda.free_all()


if __name__ == "__main__":
    if "--time" in sys.argv:
        timing()
    else:
        sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))

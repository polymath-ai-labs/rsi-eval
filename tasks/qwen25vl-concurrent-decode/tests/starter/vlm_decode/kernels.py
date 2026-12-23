import triton
import triton.language as tl

MAX_SPLIT = 64


@triton.jit
def _add_rmsnorm_kernel(res_ptr, delta_ptr, out_ptr, w_ptr, N, eps,
                        HAS_DELTA: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(res_ptr + row * N + offs, mask=mask, other=0.0)
    if HAS_DELTA:
        d = tl.load(delta_ptr + row * N + offs, mask=mask, other=0.0)
        x = (x.to(tl.float32) + d.to(tl.float32)).to(res_ptr.dtype.element_ty)
        tl.store(res_ptr + row * N + offs, x, mask=mask)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / N
    y = (xf / tl.sqrt_rn(var + eps)).to(res_ptr.dtype.element_ty)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)
    out = (w.to(tl.float32) * y.to(tl.float32)).to(res_ptr.dtype.element_ty)
    tl.store(out_ptr + row * N + offs, out, mask=mask)


def add_rmsnorm(res, delta, weight, out, eps):
    B, N = res.shape
    _add_rmsnorm_kernel[(B,)](res, delta if delta is not None else res, out, weight, N, eps,
                              HAS_DELTA=delta is not None, BLOCK=triton.next_power_of_2(N),
                              num_warps=8)


@triton.jit
def _rope_store_kernel(qkv_ptr, cos_ptr, sin_ptr, q_out_ptr, nk_ptr, nv_ptr, step_ptr,
                       s_nb, s_nh, s_nt,
                       H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    dt = qkv_ptr.dtype.element_ty
    i = tl.arange(0, HALF)
    row = qkv_ptr + b * (H + 2 * KVH) * D
    c1 = tl.load(cos_ptr + b * D + i).to(tl.float32)
    c2 = tl.load(cos_ptr + b * D + HALF + i).to(tl.float32)
    s1 = tl.load(sin_ptr + b * D + i).to(tl.float32)
    s2 = tl.load(sin_ptr + b * D + HALF + i).to(tl.float32)
    x1 = tl.load(row + h * D + i).to(tl.float32)
    x2 = tl.load(row + h * D + HALF + i).to(tl.float32)
    o1 = ((x1 * c1).to(dt).to(tl.float32) + (-x2 * s1).to(dt).to(tl.float32)).to(dt)
    o2 = ((x2 * c2).to(dt).to(tl.float32) + (x1 * s2).to(dt).to(tl.float32)).to(dt)
    if h < H:
        dst = q_out_ptr + (b * H + h) * D
        tl.store(dst + i, o1)
        tl.store(dst + HALF + i, o2)
    else:
        kh = h - H
        step = tl.load(step_ptr)
        off = b * s_nb + kh * s_nh + step * s_nt
        tl.store(nk_ptr + off + i, o1)
        tl.store(nk_ptr + off + HALF + i, o2)
        v = tl.load(row + (H + KVH + kh) * D + tl.arange(0, D))
        tl.store(nv_ptr + off + tl.arange(0, D), v)


def rope_store(qkv, cos, sin, q_out, new_k, new_v, step, num_heads, num_kv_heads, head_dim):
    B = qkv.shape[0]
    _rope_store_kernel[(B, num_heads + num_kv_heads)](
        qkv, cos, sin, q_out, new_k, new_v, step,
        new_k.stride(0), new_k.stride(1), new_k.stride(2),
        H=num_heads, KVH=num_kv_heads, D=head_dim, num_warps=1)


@triton.jit
def _silu_mul_kernel(gu_ptr, out_ptr, I, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < I
    dt = gu_ptr.dtype.element_ty
    g = tl.load(gu_ptr + b * 2 * I + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + b * 2 * I + I + offs, mask=mask, other=0.0).to(tl.float32)
    act = (g / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
    tl.store(out_ptr + b * I + offs, (act * u).to(dt), mask=mask)


def silu_mul(gate_up, out):
    B, I = out.shape
    BLOCK = 1024
    _silu_mul_kernel[(B, triton.cdiv(I, BLOCK))](gate_up, out, I, BLOCK=BLOCK, num_warps=4)


@triton.jit(do_not_specialize=["NSPLIT"])
def _attn_split_kernel(q_ptr, kp_ptr, vp_ptr, plen_ptr, nk_ptr, nv_ptr, step_ptr,
                       m_ptr, l_ptr, o_ptr, qk_scale,
                       s_nb, s_nh, s_nt, NSPLIT,
                       H: tl.constexpr, KVH: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                       D: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0)
    kh = tl.program_id(1)
    sp = tl.program_id(2)
    plen = tl.load(plen_ptr + b)
    total = plen + tl.load(step_ptr) + 1
    chunk = tl.cdiv(tl.cdiv(total, NSPLIT), BLOCK_N) * BLOCK_N
    start = sp * chunk
    end = tl.minimum(start + chunk, total)

    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    n = tl.arange(0, BLOCK_N)
    gmask = g < G
    heads = kh * G + g
    q = tl.load(q_ptr + (b * H + heads)[:, None] * D + d[None, :], mask=gmask[:, None], other=0.0)

    k_pre = tl.load(kp_ptr + b).to(q_ptr.dtype) + kh.to(tl.int64) * plen * D
    v_pre = tl.load(vp_ptr + b).to(q_ptr.dtype) + kh.to(tl.int64) * plen * D
    k_new = nk_ptr + b * s_nb + kh * s_nh
    v_new = nv_ptr + b * s_nb + kh * s_nh

    m_i = tl.full([GP], float("-inf"), tl.float32)
    l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for s0 in range(start, end, BLOCK_N):
        t = s0 + n
        valid = t < end
        pre = t < plen
        new = valid & (t >= plen)
        pre_off = t.to(tl.int64)[:, None] * D + d[None, :]
        new_off = (t - plen)[:, None] * s_nt + d[None, :]
        k = tl.where(pre[:, None],
                     tl.load(k_pre + pre_off, mask=pre[:, None], other=0.0),
                     tl.load(k_new + new_off, mask=new[:, None], other=0.0))
        v = tl.where(pre[:, None],
                     tl.load(v_pre + pre_off, mask=pre[:, None], other=0.0),
                     tl.load(v_new + new_off, mask=new[:, None], other=0.0))
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    row = (b * H + heads) * NSPLIT + sp
    tl.store(m_ptr + row, m_i, mask=gmask)
    tl.store(l_ptr + row, l_i, mask=gmask)
    tl.store(o_ptr + row[:, None] * D + d[None, :], acc, mask=gmask[:, None])


@triton.jit(do_not_specialize=["NSPLIT"])
def _attn_reduce_kernel(m_ptr, l_ptr, o_ptr, out_ptr, NSPLIT,
                        D: tl.constexpr, SP: tl.constexpr):
    bh = tl.program_id(0)
    s = tl.arange(0, SP)
    d = tl.arange(0, D)
    smask = s < NSPLIT
    m = tl.load(m_ptr + bh * NSPLIT + s, mask=smask, other=float("-inf"))
    l = tl.load(l_ptr + bh * NSPLIT + s, mask=smask, other=0.0)
    mx = tl.max(m, 0)
    w = tl.where(smask & (m > float("-inf")), tl.exp2(m - mx), 0.0)
    o = tl.load(o_ptr + (bh * NSPLIT + s)[:, None] * D + d[None, :], mask=smask[:, None], other=0.0)
    out = tl.sum(o * w[:, None], 0) / tl.sum(l * w, 0)
    tl.store(out_ptr + bh * D + d, out.to(out_ptr.dtype.element_ty))


def decode_attention(q, k_ptrs, v_ptrs, plens, new_k, new_v, step, part_m, part_l, part_o,
                     out, num_kv_heads, nsplit, scale, block_n=64):
    B, H, D = q.shape
    G = H // num_kv_heads
    _attn_split_kernel[(B, num_kv_heads, nsplit)](
        q, k_ptrs, v_ptrs, plens, new_k, new_v, step, part_m, part_l, part_o,
        scale * 1.4426950408889634,
        new_k.stride(0), new_k.stride(1), new_k.stride(2), nsplit,
        H=H, KVH=num_kv_heads, G=G, GP=max(16, triton.next_power_of_2(G)), D=D,
        BLOCK_N=block_n, num_warps=4, num_stages=2)
    _attn_reduce_kernel[(B * H,)](part_m, part_l, part_o, out, nsplit, D=D, SP=MAX_SPLIT, num_warps=4)

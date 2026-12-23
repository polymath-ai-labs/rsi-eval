import torch
import triton
import triton.language as tl


@triton.jit
def _state_update_kernel(state_ptr, slots_ptr, x_ptr, dt_ptr, A_ptr, B_ptr, C_ptr, D_ptr, y_ptr,
                         NHEADS: tl.constexpr, HEADDIM: tl.constexpr, D_STATE: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(slots_ptr + b)
    dt = tl.load(dt_ptr + b * NHEADS + h)
    dA = tl.exp(dt * tl.load(A_ptr + h))
    d = tl.load(D_ptr + h)
    n = tl.arange(0, D_STATE)
    Bv = tl.load(B_ptr + b * D_STATE + n)
    Cv = tl.load(C_ptr + b * D_STATE + n)
    base = state_ptr + (slot * NHEADS + h) * HEADDIM * D_STATE
    for p in range(HEADDIM):
        xp = tl.load(x_ptr + (b * NHEADS + h) * HEADDIM + p)
        s = tl.load(base + p * D_STATE + n).to(tl.float32)
        s = s * dA + (dt * xp) * Bv
        tl.store(base + p * D_STATE + n, s.to(state_ptr.dtype.element_ty))
        tl.store(y_ptr + (b * NHEADS + h) * HEADDIM + p, tl.sum(s * Cv, axis=0) + d * xp)


def ssm_state_update(state, slots, x, dt, A, B, C, D):
    Bsz, H, P = x.shape
    y = torch.empty(Bsz, H, P, device=x.device, dtype=torch.float32)
    _state_update_kernel[(Bsz, H)](state, slots, x, dt, A, B, C, D, y,
                                   NHEADS=H, HEADDIM=P, D_STATE=state.shape[-1], num_warps=4)
    return y

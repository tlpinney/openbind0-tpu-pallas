"""
Experimental Pallas Mosaic TPU v6e (Trillium) drop-in accelerator for
google-deepmind/alphafold3 + OpenBind-0 (Apache 2.0).

Drop-in optimizations (no fork of alphafold3 required):
  1. Pallas Mosaic TPU L-minor shared-bias VMEM Triangle Attention
  2. Pallas Mosaic TPU VMEM-fused SwiGLU + W2 TransitionBlock (zero HBM 4x hidden writes)
  3. Pallas Mosaic TPU VMEM-fused GLU replacing tokamax.gated_linear_unit
     (fixes `NotImplementedError: Not supported on TPU v6 lite`)
  4. Native 2x INT8 MXU TriangleMultiplication contraction with dynamic scaling
  5. BF16 MXU QK matmul (with FP32 accumulation + FP32 softmax) in DiffusionTransformer
     self_attention and cross_attention (removes training-only FP32 QK cast)

Note: Set LIBTPU_INIT_ARGS="--xla_jf_conv_input_fusion=false --xla_jf_conv_output_fusion=false"
before importing jax on libtpu 0.10.2 / TPU v6e to avoid the FusedSpatialMajorConvolution
fiber stack overflow during XLA lowering.
"""
import collections
import functools
import inspect
import struct
import time

import haiku as hk
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import tokamax

from alphafold3.model import model as af3_model_mod
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import utils as af3_utils
from alphafold3.model.network import atom_cross_attention
from alphafold3.model.network import diffusion_head as dh_mod
from alphafold3.model.network import diffusion_transformer as dt_mod
from alphafold3.model.network import featurization as af3_featurization
from alphafold3.model.network import modules as af3_modules
from alphafold3.model.network import noise_level_embeddings

HOOK_COUNTS = collections.Counter()

_ORIG_DPA = tokamax.dot_product_attention
_ORIG_GLU = tokamax.gated_linear_unit
_ORIG_TRANS_CALL = af3_modules.TransitionBlock.__call__
_ORIG_TRIMUL_CALL = af3_modules.TriangleMultiplication.__call__
_ORIG_SELF_ATTN = dt_mod.self_attention
_ORIG_CROSS_ATTN = dt_mod.cross_attention
_ORIG_SAMPLE_DIFFUSION = af3_model_mod.Model._sample_diffusion
_ORIG_DIFF_HEAD_CALL = dh_mod.DiffusionHead.__call__
_ORIG_TRANSFORMER_CALL = dt_mod.Transformer.__call__
_ORIG_CROSS_ATT_TRANS_CALL = dt_mod.CrossAttTransformer.__call__
_ORIG_ADAPTIVE_LN = dt_mod.adaptive_layernorm

_ACTIVE_ATOM_SUBSETS: int | None = None


def set_active_atom_subsets(n_subsets: int | None):
    """Optional bit-exact active atom subset count (must cover all non-zero atoms + 4-subset margin)."""
    global _ACTIVE_ATOM_SUBSETS
    _ACTIVE_ATOM_SUBSETS = n_subsets


def compute_active_atom_subsets(batch_np: dict) -> int | None:
    """Compute a bit-exact active atom subset count (mult of 16, +4-subset margin) from batch_np."""
    mask = None
    for key in ("pred_dense_atom_mask", "ref_mask", "atom_mask"):
        val = batch_np.get(key)
        if val is not None:
            mask = val
            break
    if mask is None:
        return None
    n_real_atoms = int(np.sum(np.asarray(mask) > 0))
    if n_real_atoms <= 0:
        return None
    return (((n_real_atoms + 31) // 32) + 4 + 15) // 16 * 16


def _fast_adaptive_layernorm(x, single_cond, name):
    """Adaptive LayerNorm with use_fast_variance=True for TPU v6e VPU speed."""
    if single_cond is None:
        return hm.LayerNorm(name=f"{name}layer_norm", use_fast_variance=True)(x)
    x = hm.LayerNorm(
        name=f"{name}layer_norm",
        use_fast_variance=True,
        create_scale=False,
        create_offset=False,
    )(x)
    single_cond = hm.LayerNorm(
        name=f"{name}single_cond_layer_norm",
        use_fast_variance=True,
        create_offset=False,
    )(single_cond)
    single_scale = hm.Linear(
        x.shape[-1], initializer="zeros", use_bias=True, name=f"{name}single_cond_scale"
    )(single_cond)
    single_bias = hm.Linear(
        x.shape[-1], initializer="zeros", name=f"{name}single_cond_bias"
    )(single_cond)
    return jax.nn.sigmoid(single_scale) * x + single_bias


def _read_exact(f, n_bytes: int, context: str) -> bytes:
    data = f.read(n_bytes)
    if len(data) != n_bytes:
        raise ValueError(f"Truncated checkpoint while reading {context}: expected {n_bytes} bytes, got {len(data)}")
    return data


def load_openbind0_haiku_params(path: str) -> hk.Params:
    """Load Apache 2.0 openbind0.int8.bin into nested Haiku params with group-128 dequant."""
    t0 = time.perf_counter()
    raw_records = {}
    with open(path, "rb") as f:
        while True:
            hdr = f.read(20)
            if len(hdr) == 0:
                break
            if len(hdr) < 20:
                raise ValueError(f"Truncated record header in {path}: expected 20 bytes, got {len(hdr)}")
            pl_len, nl_len, dl_len, nd, nb = struct.unpack("<5I", hdr)
            scope = _read_exact(f, pl_len, "scope").decode("utf-8")
            name = _read_exact(f, nl_len, "name").decode("utf-8")
            dt = _read_exact(f, dl_len, "dtype").decode("utf-8")
            shape = struct.unpack(f"<{nd}I", _read_exact(f, nd * 4, f"shape for {scope}/{name}")) if nd > 0 else ()
            buf = _read_exact(f, nb, f"buffer for {scope}/{name}")
            raw_records[(scope, name)] = (dt, shape, buf)

    params = collections.defaultdict(dict)
    n_deq = 0
    for (scope, name), (dt, shape, buf) in raw_records.items():
        if scope == "__meta__" or name.endswith("__q_scale"):
            continue
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        if dt == "int8":
            if not shape or shape[-1] <= 0:
                raise ValueError(f"Invalid shape {shape} for int8 weight {scope}/{name}")
            if len(buf) < n:
                raise ValueError(f"Buffer too small for int8 tensor {scope}/{name}: need {n} bytes, got {len(buf)}")
            arr = np.frombuffer(buf, dtype=np.int8)[:n].astype(np.float32)
            sc_rec = raw_records.get((scope, name + "__q_scale"))
            if sc_rec is None:
                raise ValueError(f"Missing required __q_scale tensor for int8 weight {scope}/{name}")
            sc_dt, sc_shape, sc_buf = sc_rec
            if sc_dt != "float32":
                raise ValueError(
                    f"Invalid scale dtype '{sc_dt}' for {scope}/{name}__q_scale: expected 'float32'"
                )
            block = shape[-1]
            if len(sc_shape) not in (1, 2) or sc_shape[-1] != block:
                raise ValueError(
                    f"Incompatible scale shape {sc_shape} for {scope}/{name} (weight shape {shape})"
                )
            rows = n // block
            row_blocks = 1 if len(sc_shape) == 1 else sc_shape[0]
            if row_blocks <= 0:
                raise ValueError(f"Invalid scale row_blocks {row_blocks} for {scope}/{name}__q_scale")
            needed_sc = row_blocks * block
            if len(sc_buf) < needed_sc * 4:
                raise ValueError(
                    f"Scale buffer too small for {scope}/{name}__q_scale: need {needed_sc * 4} bytes, got {len(sc_buf)}"
                )
            sc_2d = np.frombuffer(sc_buf, dtype=np.float32)[:needed_sc].reshape(row_blocks, block)
            grp = (rows + row_blocks - 1) // row_blocks
            row_idx = np.minimum(np.arange(rows) // grp, row_blocks - 1)
            out = (arr.reshape(rows, block) * sc_2d[row_idx]).reshape(shape)
            params[scope][name] = jnp.asarray(out, dtype=jnp.bfloat16)
            n_deq += 1
        elif dt == "float16":
            if len(buf) < n * 2:
                raise ValueError(f"Buffer too small for float16 tensor {scope}/{name}: need {n * 2} bytes, got {len(buf)}")
            out = np.frombuffer(buf, dtype=np.float16)[:n].reshape(shape)
            params[scope][name] = jnp.asarray(out, dtype=jnp.bfloat16)
        elif dt == "bfloat16":
            if len(buf) < n * 2:
                raise ValueError(f"Buffer too small for bfloat16 tensor {scope}/{name}: need {n * 2} bytes, got {len(buf)}")
            u16 = np.frombuffer(buf, dtype=np.uint16)[:n].astype(np.uint32) << 16
            out = u16.view(np.float32).reshape(shape)
            params[scope][name] = jnp.asarray(out, dtype=jnp.bfloat16)
        elif dt == "float32":
            if len(buf) < n * 4:
                raise ValueError(f"Buffer too small for float32 tensor {scope}/{name}: need {n * 4} bytes, got {len(buf)}")
            out = np.frombuffer(buf, dtype=np.float32)[:n].reshape(shape)
            params[scope][name] = jnp.asarray(out, dtype=jnp.float32)
        else:
            raise ValueError(f"Unsupported dtype {dt} for {scope}/{name}")

    params = {k: dict(v) for k, v in params.items()}
    jax.block_until_ready(params)
    print(
        f"[weights] Loaded {len(params)} Haiku scopes ({n_deq} int8 dequantized) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return params


def sanitize_finite_float(val) -> float | None:
    """Return float(val) if finite, else None (safe for strict JSON allow_nan=False)."""
    if val is None:
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def select_best_result(inf_results):
    """Select the highest-ranked AF3 InferenceResult by finite metadata['ranking_score']."""
    if not inf_results:
        raise ValueError("No inference results produced")

    scored = []
    for res in inf_results:
        score = sanitize_finite_float(res.metadata.get("ranking_score"))
        if score is not None:
            scored.append((score, res))

    if not scored:
        raise ValueError("No inference results with finite ranking_score")

    return max(scored, key=lambda pair: pair[0])[1]


def patch_openbind0_diffusion_head(params: hk.Params) -> bool:
    """Pad DiffusionHead target_feat 447 -> 449 when OpenBind-0 uses 833-wide conditioning."""
    sc_norm = params.get("diffuser/~/diffusion_head/single_cond_initial_norm", {}).get("scale")
    if sc_norm is None or sc_norm.shape[0] != 833:
        return False
    orig_cond = dh_mod.DiffusionHead._conditioning
    sig_cond = inspect.signature(orig_cond)

    def _ob0_cond(self, *args, **kwargs):
        bound = sig_cond.bind(self, *args, **kwargs)
        if "embeddings" in bound.arguments and isinstance(bound.arguments["embeddings"], dict):
            emb = dict(bound.arguments["embeddings"])
            if "target_feat" in emb and emb["target_feat"].shape[-1] == 447:
                emb["target_feat"] = jnp.pad(emb["target_feat"], ((0, 0), (0, 2)))
            bound.arguments["embeddings"] = emb
        return orig_cond(*bound.args, **bound.kwargs)

    dh_mod.DiffusionHead._conditioning = _ob0_cond
    dh_mod.DiffusionHead._ob0_pad_target_feat = True
    return True


def _pallas_glu(x, weights, activation=jax.nn.swish, precision=None, **kwargs):
    orig_shape = x.shape[:-1]
    C = x.shape[-1]
    H_mid = weights.shape[-1]
    M = int(np.prod(orig_shape))
    w0 = weights[:, 0, :].astype(jnp.bfloat16)
    w1 = weights[:, 1, :].astype(jnp.bfloat16)
    x2d = x.reshape(M, C).astype(jnp.bfloat16)

    if C % 128 == 0 and H_mid % 128 == 0 and M >= 4096 and M % 4096 == 0:
        BM = 4096

        def glu_k(x_ref, w0_ref, w1_ref, y_ref):
            xm = x_ref[...]
            a = jax.lax.dot(xm, w0_ref[...], preferred_element_type=jnp.float32)
            b = jax.lax.dot(xm, w1_ref[...], preferred_element_type=jnp.float32)
            y_ref[...] = (activation(a) * b).astype(jnp.bfloat16)

        out2d = pl.pallas_call(
            glu_k,
            out_shape=jax.ShapeDtypeStruct((M, H_mid), jnp.bfloat16),
            grid=(M // BM,),
            in_specs=[
                pl.BlockSpec((BM, C), lambda i: (i, 0)),
                pl.BlockSpec((C, H_mid), lambda i: (0, 0)),
                pl.BlockSpec((C, H_mid), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((BM, H_mid), lambda i: (i, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(x2d, w0, w1)
        return out2d.reshape(orig_shape + (H_mid,))

    a = jax.lax.dot(x2d, w0, preferred_element_type=jnp.float32)
    b = jax.lax.dot(x2d, w1, preferred_element_type=jnp.float32)
    return (activation(a) * b).astype(x.dtype).reshape(orig_shape + (H_mid,))


def _ln_t(xt, gcol, bcol, eps=1e-5):
    """Channel-first [C, N] LayerNorm in FP32 via TPU sublane (axis=0) reductions."""
    mean = jnp.mean(xt, axis=0, keepdims=True)
    cen = xt - mean
    rstd = jax.lax.rsqrt(jnp.mean(cen * cen, axis=0, keepdims=True) + eps)
    return cen * rstd * gcol + bcol


def _pallas_swiglu_w2(x, w1a, w1b, w2, ln_scale=None, ln_offset=None, interpret=False):
    orig_shape = x.shape[:-1]
    C = x.shape[-1]
    H_mid = w1a.shape[-1]
    M = int(np.prod(orig_shape))
    x2d = x.reshape(M, C).astype(jnp.bfloat16)

    if ln_scale is not None and ln_offset is not None:
        # BM=2048 keeps peak VMEM well under v6e's 32 MiB budget (~13.5 MiB for C=128, H_mid=512)
        # while saturating the 256x256 MXU (8x tile width).
        BM = 2048 if M % 2048 == 0 else (1024 if M % 1024 == 0 else (256 if M % 256 == 0 else 128))
        w1at_bf = w1a.T.astype(jnp.bfloat16)
        w1bt_bf = w1b.T.astype(jnp.bfloat16)
        w2t_bf = w2.T.astype(jnp.bfloat16)
        gcol = ln_scale.astype(jnp.float32).reshape(C, 1)
        bcol = ln_offset.astype(jnp.float32).reshape(C, 1)

        def trans_ln_k(x_ref, gcol_ref, bcol_ref, w1at_ref, w1bt_ref, w2t_ref, y_ref):
            xt = x_ref[...].astype(jnp.float32).T
            xn = _ln_t(xt, gcol_ref[...], bcol_ref[...], 1e-5).astype(jnp.bfloat16)
            a = jax.lax.dot(w1at_ref[...], xn, preferred_element_type=jnp.float32)
            b = jax.lax.dot(w1bt_ref[...], xn, preferred_element_type=jnp.float32)
            sw = (jax.nn.silu(a) * b).astype(jnp.bfloat16)
            outt = jax.lax.dot(w2t_ref[...], sw, preferred_element_type=jnp.float32)
            y_ref[...] = outt.astype(jnp.bfloat16).T

        out2d = pl.pallas_call(
            trans_ln_k,
            out_shape=jax.ShapeDtypeStruct((M, C), jnp.bfloat16),
            grid=(M // BM,),
            in_specs=[
                pl.BlockSpec((BM, C), lambda i: (i, 0)),
                pl.BlockSpec((C, 1), lambda i: (0, 0)),
                pl.BlockSpec((C, 1), lambda i: (0, 0)),
                pl.BlockSpec((H_mid, C), lambda i: (0, 0)),
                pl.BlockSpec((H_mid, C), lambda i: (0, 0)),
                pl.BlockSpec((C, H_mid), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((BM, C), lambda i: (i, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=interpret,
        )(x2d, gcol, bcol, w1at_bf, w1bt_bf, w2t_bf)
        return out2d.reshape(orig_shape + (C,))

    BM = 4096 if M % 4096 == 0 else (1024 if M % 1024 == 0 else (256 if M % 256 == 0 else 128))
    w1a_bf = w1a.astype(jnp.bfloat16)
    w1b_bf = w1b.astype(jnp.bfloat16)
    w2_bf = w2.astype(jnp.bfloat16)

    def trans_k(x_ref, w1a_ref, w1b_ref, w2_ref, y_ref):
        xm = x_ref[...]
        a = jax.lax.dot(xm, w1a_ref[...], preferred_element_type=jnp.float32)
        b = jax.lax.dot(xm, w1b_ref[...], preferred_element_type=jnp.float32)
        sw = (jax.nn.silu(a) * b).astype(jnp.bfloat16)
        y_ref[...] = jax.lax.dot(sw, w2_ref[...], preferred_element_type=jnp.float32).astype(
            jnp.bfloat16
        )

    out2d = pl.pallas_call(
        trans_k,
        out_shape=jax.ShapeDtypeStruct((M, C), jnp.bfloat16),
        grid=(M // BM,),
        in_specs=[
            pl.BlockSpec((BM, C), lambda i: (i, 0)),
            pl.BlockSpec((C, H_mid), lambda i: (0, 0)),
            pl.BlockSpec((C, H_mid), lambda i: (0, 0)),
            pl.BlockSpec((H_mid, C), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((BM, C), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
    )(x2d, w1a_bf, w1b_bf, w2_bf)
    return out2d.reshape(orig_shape + (C,))


def _pallas_dpa(q, k, v, mask=None, bias=None, **kwargs):
    if (
        q.ndim == 4
        and k.shape == q.shape
        and v.shape == q.shape
        and bias is not None
        and bias.ndim == 4
        and bias.shape[0] == 1
    ):
        B, L, H, D = q.shape
        BB = 8 if B % 8 == 0 else 0
        if L % 128 == 0 and BB > 0 and L <= 1536:
            HOOK_COUNTS["pallas_dpa"] += 1
            scale = 1.0 / (D**0.5)
            qt = jnp.transpose(q, (2, 0, 3, 1)).astype(jnp.bfloat16)
            kt = jnp.transpose(k, (2, 0, 3, 1)).astype(jnp.bfloat16)
            vt = jnp.transpose(v, (2, 0, 3, 1)).astype(jnp.bfloat16)
            bt = bias[0].astype(jnp.float32)
            if mask is not None:
                m2d = jnp.where(mask[:, 0, 0, :], 0.0, -1e9).astype(jnp.float32)
            else:
                m2d = jnp.zeros((B, L), dtype=jnp.float32)

            def ta_k(q_ref, k_ref, v_ref, b_ref, m_ref, o_ref):
                bh = b_ref[0, :, :]
                m_all = m_ref[...]
                for bi in range(BB):
                    s = (
                        jax.lax.dot_general(
                            q_ref[0, bi],
                            k_ref[0, bi],
                            (((0,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        * scale
                        + bh
                        + m_all[bi : bi + 1, :]
                    )
                    mx = jnp.max(s, axis=-1, keepdims=True)
                    p = jnp.exp(s - mx)
                    p_bf = (p / jnp.sum(p, axis=-1, keepdims=True)).astype(jnp.bfloat16)
                    o_ref[0, bi] = jax.lax.dot_general(
                        v_ref[0, bi],
                        p_bf,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    ).astype(jnp.bfloat16)

            ot = pl.pallas_call(
                ta_k,
                out_shape=jax.ShapeDtypeStruct((H, B, D, L), jnp.bfloat16),
                grid=(H, B // BB),
                in_specs=[
                    pl.BlockSpec((1, BB, D, L), lambda h, bi: (h, bi, 0, 0)),
                    pl.BlockSpec((1, BB, D, L), lambda h, bi: (h, bi, 0, 0)),
                    pl.BlockSpec((1, BB, D, L), lambda h, bi: (h, bi, 0, 0)),
                    pl.BlockSpec((1, L, L), lambda h, bi: (h, 0, 0)),
                    pl.BlockSpec((BB, L), lambda h, bi: (bi, 0)),
                ],
                out_specs=pl.BlockSpec((1, BB, D, L), lambda h, bi: (h, bi, 0, 0)),
                compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
            )(qt, kt, vt, bt, m2d)
            return jnp.transpose(ot, (1, 3, 0, 2)).astype(q.dtype)

    return _ORIG_DPA(q, k, v, mask=mask, bias=bias, **kwargs)


def _pallas_transition_call(self, act, broadcast_dim=0):
    num_channels = act.shape[-1]
    num_intermediate = int(num_channels * self.config.num_intermediate_factor)
    M = int(np.prod(act.shape[:-1]))
    if num_channels % 128 == 0 and num_intermediate % 128 == 0 and M >= 4096 and M % 4096 == 0:
        w1, b1 = hm.haiku_linear_get_params(
            act, num_output=num_intermediate * 2, initializer="relu", name="transition1"
        )
        dummy_mid = jnp.zeros((1, num_intermediate), dtype=act.dtype)
        w2, b2 = hm.haiku_linear_get_params(
            dummy_mid,
            num_output=num_channels,
            initializer=self.global_config.final_init,
            name="transition2",
        )
        if b1 is None and b2 is None:
            with hk.experimental.name_scope("input_layer_norm"):
                ln_scale = hk.get_parameter("scale", (num_channels,), dtype=jnp.float32, init=jnp.ones)
                ln_offset = hk.get_parameter("offset", (num_channels,), dtype=jnp.float32, init=jnp.zeros)
            HOOK_COUNTS["pallas_trans"] += 1
            w1r = jnp.reshape(w1, (num_channels, 2, num_intermediate))
            return _pallas_swiglu_w2(
                act, w1r[:, 0, :], w1r[:, 1, :], w2, ln_scale=ln_scale, ln_offset=ln_offset
            ).astype(act.dtype)
    act = hm.LayerNorm(name="input_layer_norm")(act)
    w1, _ = hm.haiku_linear_get_params(
        act, num_output=num_intermediate * 2, initializer="relu", name="transition1"
    )
    w1r = jnp.reshape(w1, (len(w1), 2, num_intermediate))
    c = _pallas_glu(x=act, weights=w1r, activation=jax.nn.swish)
    return hm.Linear(num_channels, initializer=self.global_config.final_init, name="transition2")(c)


def _pallas_trimul_fused_128(
    input_act,
    mask_2d,
    w_all,
    w_out,
    cn_scale,
    cn_offset,
    equation,
    ln_scale=None,
    ln_offset=None,
    interpret=False,
):
    """Fused Pallas VMEM TriMul (sublane-LN Pre -> INT8 MXU -> sublane-LN Post) for C=128, L*L % 4096 == 0."""
    L = input_act.shape[0]
    N2 = L * L
    BN = 2048
    x2d = input_act.reshape(N2, 128).astype(jnp.bfloat16)
    m_row = mask_2d.reshape(1, N2).astype(jnp.float32)
    w_all_t = w_all.T.astype(jnp.bfloat16)

    if ln_scale is not None and ln_offset is not None:
        ls_col = ln_scale.astype(jnp.float32).reshape(128, 1)
        lo_col = ln_offset.astype(jnp.float32).reshape(128, 1)

        def pre_ln_k(x_ref, m_ref, wall_t_ref, ls_ref, lo_ref, a_ref, b_ref, og_ref):
            xt = x_ref[...].astype(jnp.float32).T
            xn = _ln_t(xt, ls_ref[...], lo_ref[...], 1e-5).astype(jnp.bfloat16)
            p5 = jax.lax.dot(wall_t_ref[...], xn, preferred_element_type=jnp.float32)
            mf = m_ref[...].astype(jnp.float32)
            a_ref[...] = (p5[0:128, :] * jax.nn.sigmoid(p5[128:256, :]) * mf).astype(jnp.bfloat16)
            b_ref[...] = (p5[256:384, :] * jax.nn.sigmoid(p5[384:512, :]) * mf).astype(jnp.bfloat16)
            og_ref[...] = jax.nn.sigmoid(p5[512:640, :]).astype(jnp.bfloat16)

        a_bf, b_bf, og_bf = pl.pallas_call(
            pre_ln_k,
            out_shape=(
                jax.ShapeDtypeStruct((128, N2), jnp.bfloat16),
                jax.ShapeDtypeStruct((128, N2), jnp.bfloat16),
                jax.ShapeDtypeStruct((128, N2), jnp.bfloat16),
            ),
            grid=(N2 // BN,),
            in_specs=[
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((1, BN), lambda i: (0, i)),
                pl.BlockSpec((640, 128), lambda i: (0, 0)),
                pl.BlockSpec((128, 1), lambda i: (0, 0)),
                pl.BlockSpec((128, 1), lambda i: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((128, BN), lambda i: (0, i)),
                pl.BlockSpec((128, BN), lambda i: (0, i)),
                pl.BlockSpec((128, BN), lambda i: (0, i)),
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=interpret,
        )(x2d, m_row, w_all_t, ls_col, lo_col)
    else:
        def pre_k(x_ref, m_ref, wall_t_ref, a_ref, b_ref, og_ref):
            xn = x_ref[...].T
            p5 = jax.lax.dot(wall_t_ref[...], xn, preferred_element_type=jnp.float32)
            mf = m_ref[...].astype(jnp.float32)
            a_ref[...] = (p5[0:128, :] * jax.nn.sigmoid(p5[128:256, :]) * mf).astype(jnp.bfloat16)
            b_ref[...] = (p5[256:384, :] * jax.nn.sigmoid(p5[384:512, :]) * mf).astype(jnp.bfloat16)
            og_ref[...] = jax.nn.sigmoid(p5[512:640, :]).astype(jnp.bfloat16)

        a_bf, b_bf, og_bf = pl.pallas_call(
            pre_k,
            out_shape=(
                jax.ShapeDtypeStruct((128, N2), jnp.bfloat16),
                jax.ShapeDtypeStruct((128, N2), jnp.bfloat16),
                jax.ShapeDtypeStruct((128, N2), jnp.bfloat16),
            ),
            grid=(N2 // BN,),
            in_specs=[
                pl.BlockSpec((BN, 128), lambda i: (i, 0)),
                pl.BlockSpec((1, BN), lambda i: (0, i)),
                pl.BlockSpec((640, 128), lambda i: (0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((128, BN), lambda i: (0, i)),
                pl.BlockSpec((128, BN), lambda i: (0, i)),
                pl.BlockSpec((128, BN), lambda i: (0, i)),
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=interpret,
        )(x2d, m_row, w_all_t)

    # Dynamic per-tensor INT8 MXU contraction (2x TOPS vs BF16)
    a3 = a_bf.reshape(128, L, L)
    b3 = b_bf.reshape(128, L, L)
    sa = jnp.maximum(jnp.max(jnp.abs(a3.astype(jnp.float32))), 1e-6) / 127.0
    sb = jnp.maximum(jnp.max(jnp.abs(b3.astype(jnp.float32))), 1e-6) / 127.0
    aq = jnp.round(a3.astype(jnp.float32) / sa).astype(jnp.int8)
    bq = jnp.round(b3.astype(jnp.float32) / sb).astype(jnp.int8)
    if equation == "cik,cjk->cij":
        c_i32 = jax.lax.dot_general(aq, bq, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.int32)
    else:
        c_i32 = jax.lax.dot_general(bq, aq, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.int32)
    c2d = (c_i32.astype(jnp.float32) * (sa * sb)).astype(jnp.bfloat16).reshape(128, N2)

    w_out_t = w_out.T.astype(jnp.bfloat16)
    cs_col = cn_scale.astype(jnp.float32).reshape(128, 1)
    co_col = cn_offset.astype(jnp.float32).reshape(128, 1)

    def post_k(c_ref, og_ref, wout_t_ref, cs_ref, co_ref, y_ref):
        cf = c_ref[...].astype(jnp.float32)
        cn = _ln_t(cf, cs_ref[...], co_ref[...], 1e-5).astype(jnp.bfloat16)
        out = jax.lax.dot(wout_t_ref[...], cn, preferred_element_type=jnp.float32)
        y_ref[...] = (out * og_ref[...].astype(jnp.float32)).astype(jnp.bfloat16).T

    y2d = pl.pallas_call(
        post_k,
        out_shape=jax.ShapeDtypeStruct((N2, 128), jnp.bfloat16),
        grid=(N2 // BN,),
        in_specs=[
            pl.BlockSpec((128, BN), lambda i: (0, i)),
            pl.BlockSpec((128, BN), lambda i: (0, i)),
            pl.BlockSpec((128, 128), lambda i: (0, 0)),
            pl.BlockSpec((128, 1), lambda i: (0, 0)),
            pl.BlockSpec((128, 1), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((BN, 128), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
    )(c2d, og_bf, w_out_t, cs_col, co_col)
    return y2d.reshape(L, L, 128).astype(input_act.dtype)


def _pallas_trimul_call(self, act, mask):
    num_channels = act.shape[-1]
    equation = {
        "ikc,jkc->ijc": "cik,cjk->cij",
        "kjc,kic->ijc": "ckj,cki->cij",
    }[self.config.equation]

    N2 = act.shape[0] * act.shape[1]
    if num_channels == 128 and N2 >= 4096 and N2 % 4096 == 0:
        weights_projection, b_proj = hm.haiku_linear_get_params(
            act, num_output=num_channels * 2, name="projection"
        )
        weights_gate, b_gate = hm.haiku_linear_get_params(
            act, num_output=num_channels * 2, initializer=self.global_config.final_init, name="gate"
        )
        w_out, b_out = hm.haiku_linear_get_params(
            act, num_output=128, initializer=self.global_config.final_init, name="output_projection"
        )
        w_og, b_og = hm.haiku_linear_get_params(
            act, num_output=128, initializer="zeros", name="gating_linear"
        )
        if b_proj is None and b_gate is None and b_out is None and b_og is None:
            with hk.experimental.name_scope("left_norm_input"):
                ln_scale = hk.get_parameter("scale", (128,), dtype=jnp.float32, init=jnp.ones)
                ln_offset = hk.get_parameter("offset", (128,), dtype=jnp.float32, init=jnp.zeros)
            with hk.experimental.name_scope("center_norm"):
                cn_scale = hk.get_parameter("scale", (128,), dtype=jnp.float32, init=jnp.ones)
                cn_offset = hk.get_parameter("offset", (128,), dtype=jnp.float32, init=jnp.zeros)
            HOOK_COUNTS["fused_trimul_v5"] += 1
            w_all = jnp.concatenate(
                [
                    weights_projection[:, 0::2],
                    weights_gate[:, 0::2],
                    weights_projection[:, 1::2],
                    weights_gate[:, 1::2],
                    w_og,
                ],
                axis=-1,
            ).astype(jnp.bfloat16)
            return _pallas_trimul_fused_128(
                act,
                mask,
                w_all,
                w_out.astype(jnp.bfloat16),
                cn_scale,
                cn_offset,
                equation,
                ln_scale=ln_scale,
                ln_offset=ln_offset,
            )

    act = hm.LayerNorm(name="left_norm_input")(act)
    input_act = act
    weights_projection, _ = hm.haiku_linear_get_params(
        act, num_output=num_channels * 2, name="projection"
    )
    weights_gate, _ = hm.haiku_linear_get_params(
        act, num_output=num_channels * 2, initializer=self.global_config.final_init, name="gate"
    )

    mask_3d = mask[None, ...]
    weights_glu = jnp.stack([weights_gate, weights_projection], axis=1)
    projection = _pallas_glu(act, weights_glu, activation=jax.nn.sigmoid)
    projection = jnp.transpose(projection, (2, 0, 1))
    projection *= mask_3d

    projection = projection.reshape(num_channels, 2, *projection.shape[1:])
    a, b = jnp.split(projection, 2, axis=1)
    a, b = jnp.squeeze(a, axis=1), jnp.squeeze(b, axis=1)

    HOOK_COUNTS["int8_trimul"] += 1
    sa = jnp.maximum(jnp.max(jnp.abs(a.astype(jnp.float32))), 1e-6) / 127.0
    sb = jnp.maximum(jnp.max(jnp.abs(b.astype(jnp.float32))), 1e-6) / 127.0
    aq = jnp.round(a.astype(jnp.float32) / sa).astype(jnp.int8)
    bq = jnp.round(b.astype(jnp.float32) / sb).astype(jnp.int8)
    if equation == "cik,cjk->cij":
        c_i32 = jax.lax.dot_general(
            aq, bq, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.int32
        )
    else:
        c_i32 = jax.lax.dot_general(
            bq, aq, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.int32
        )
    act = (c_i32.astype(jnp.float32) * (sa * sb)).astype(a.dtype)

    act = hm.LayerNorm(name="center_norm", axis=0, param_axis=0)(act)
    act = jnp.transpose(act, (1, 2, 0))
    act = hm.Linear(
        num_channels, initializer=self.global_config.final_init, name="output_projection"
    )(act)
    gate_values = hm.Linear(
        num_channels, bias_init=1.0, initializer="zeros", name="gating_linear"
    )(input_act)
    act *= jax.nn.sigmoid(gate_values)
    return act


def _bf16_self_attention(x, mask, pair_logits, config, global_config, single_cond=None, name=""):
    HOOK_COUNTS["bf16_self_attn"] += 1
    bias = (1e9 * (mask - 1.0))[..., None, None, :].astype(jnp.float32)
    x = dt_mod.adaptive_layernorm(x, single_cond, name=name)
    num_channels = x.shape[-1]
    key_dim = (config.key_dim if config.key_dim is not None else num_channels) // config.num_head
    value_dim = (
        config.value_dim if config.value_dim is not None else num_channels
    ) // config.num_head

    q = hm.Linear((config.num_head, key_dim), use_bias=True, name=f"{name}q_projection")(x)
    k = hm.Linear((config.num_head, key_dim), use_bias=False, name=f"{name}k_projection")(x)
    logits = (
        jnp.einsum(
            "...qhc,...khc->...hqk",
            (q * (key_dim**-0.5)).astype(jnp.bfloat16),
            k.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
        + bias
    )
    if pair_logits is not None:
        logits += pair_logits.astype(jnp.float32)
    weights = jax.nn.softmax(logits, axis=-1).astype(x.dtype)

    v = hm.Linear((config.num_head, value_dim), use_bias=False, name=f"{name}v_projection")(x)
    weighted_avg = jnp.einsum(
        "...hqk,...khc->...qhc",
        weights.astype(jnp.bfloat16),
        v.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    ).astype(x.dtype)
    weighted_avg = jnp.reshape(weighted_avg, weighted_avg.shape[:-2] + (-1,))
    gate_logits = hm.Linear(
        config.num_head * value_dim, bias_init=1.0, initializer="zeros", name=f"{name}gating_query"
    )(x)
    weighted_avg *= jax.nn.sigmoid(gate_logits)
    return dt_mod.adaptive_zero_init(weighted_avg, num_channels, single_cond, global_config, name)


def _bf16_cross_attention(
    x_q,
    x_k,
    mask_q,
    mask_k,
    config,
    global_config,
    pair_logits=None,
    single_cond_q=None,
    single_cond_k=None,
    name="",
):
    HOOK_COUNTS["bf16_cross_attn"] += 1
    bias = (
        1e9 * (mask_q - 1.0)[..., None, :, None] * (mask_k - 1.0)[..., None, None, :]
    ).astype(jnp.float32)
    x_q = dt_mod.adaptive_layernorm(x_q, single_cond_q, name=f"{name}q")
    x_k = dt_mod.adaptive_layernorm(x_k, single_cond_k, name=f"{name}k")
    key_dim = config.key_dim // config.num_head
    value_dim = config.value_dim // config.num_head

    q = hm.Linear((config.num_head, key_dim), use_bias=True, name=f"{name}q_projection")(x_q)
    k = hm.Linear((config.num_head, key_dim), use_bias=False, name=f"{name}k_projection")(x_k)
    logits = (
        jnp.einsum(
            "...qhc,...khc->...hqk",
            (q * (key_dim**-0.5)).astype(jnp.bfloat16),
            k.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        )
        + bias
    )
    if pair_logits is not None:
        logits += pair_logits.astype(jnp.float32)
    weights = jax.nn.softmax(logits, axis=-1).astype(x_q.dtype)

    v = hm.Linear((config.num_head, value_dim), use_bias=False, name=f"{name}v_projection")(x_k)
    weighted_avg = jnp.einsum(
        "...hqk,...khc->...qhc",
        weights.astype(jnp.bfloat16),
        v.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    ).astype(x_q.dtype)
    weighted_avg = jnp.reshape(weighted_avg, weighted_avg.shape[:-2] + (-1,))
    gate_logits = hm.Linear(
        config.num_head * value_dim, bias_init=1.0, initializer="zeros", name=f"{name}gating_query"
    )(x_q)
    weighted_avg *= jax.nn.sigmoid(gate_logits)
    return dt_mod.adaptive_zero_init(
        weighted_avg, x_q.shape[-1], single_cond_q, global_config, name
    )


def _pallas_transformer_call(self, act, mask, single_cond, pair_cond, precomputed_pair_logits=None, only_pair_logits=False):
    """Hoistable DiffTok Transformer: precomputes (num_super, super_size, H, L, L) pair_logits ONCE."""
    num_super_blocks = self.config.num_blocks // self.config.super_block_size
    if only_pair_logits:
        if pair_cond is None:
            return None
        pair_act = hm.LayerNorm(
            name="pair_input_layer_norm",
            use_fast_variance=False,
            create_offset=False,
        )(pair_cond)
        with hk.experimental.name_scope("__layer_stack_with_per_layer"):
            with hk.experimental.name_scope("pair_logits_projection"):
                w_plog = hk.get_parameter(
                    "weights",
                    (
                        num_super_blocks,
                        pair_act.shape[-1],
                        self.config.super_block_size,
                        self.config.attention.num_head,
                    ),
                    dtype=pair_act.dtype,
                    init=jnp.zeros,
                )
        return jnp.einsum(
            "ijc,scnh->snhij",
            pair_act.astype(jnp.bfloat16),
            w_plog.astype(jnp.bfloat16),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def block(act_in, pair_logits):
        act_in += dt_mod.self_attention(
            act_in,
            mask,
            pair_logits,
            self.config.attention,
            self.global_config,
            single_cond,
            name=self.name,
        )
        act_in += dt_mod.transition_block(
            act_in,
            self.config.num_intermediate_factor,
            self.global_config,
            single_cond,
            name=self.name,
        )
        return act_in, None

    if precomputed_pair_logits is not None:
        HOOK_COUNTS["hoisted_pair_logits"] += 1

        def super_block_fast(act_in, pair_logits_sb):
            return hk.experimental.layer_stack(
                self.config.super_block_size, with_per_layer_inputs=True
            )(block)(act_in, pair_logits_sb)

        return hk.experimental.layer_stack(
            num_super_blocks, with_per_layer_inputs=True
        )(super_block_fast)(act, precomputed_pair_logits)[0]

    return _ORIG_TRANSFORMER_CALL(self, act, mask, single_cond, pair_cond)


def _hoist_atom_static_cond(trunk_single_cond, trunk_pair_cond, config, global_config, batch, name):
    """Compute ONLY the step-invariant conditioning of atom_cross_att_encoder (creates each Haiku module once)."""
    c = config
    token_atoms_single_cond, _ = atom_cross_attention._per_atom_conditioning(config, batch, name)
    token_atoms_mask = batch.predicted_structure_info.atom_mask
    queries_single_cond = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, token_atoms_single_cond, layout_axes=(-3, -2)
    )
    queries_mask = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, token_atoms_mask, layout_axes=(-2, -1)
    )
    if trunk_single_cond is not None:
        tsc = hm.Linear(
            c.per_atom_channels, initializer=global_config.final_init, name=f"{name}_embed_trunk_single_cond"
        )(
            hm.LayerNorm(
                use_fast_variance=False, create_offset=False, name=f"{name}_lnorm_trunk_single_cond"
            )(trunk_single_cond)
        )
        queries_single_cond += atom_layout.convert(
            batch.atom_cross_att.tokens_to_queries, tsc, layout_axes=(-2,)
        )
    keys_single_cond = atom_layout.convert(
        batch.atom_cross_att.queries_to_keys, queries_single_cond, layout_axes=(-3, -2)
    )
    keys_mask = atom_layout.convert(
        batch.atom_cross_att.queries_to_keys, queries_mask, layout_axes=(-2, -1)
    )
    row_act = hm.Linear(c.per_atom_pair_channels, name=f"{name}_single_to_pair_cond_row")(
        jax.nn.relu(queries_single_cond)
    )
    col_act = hm.Linear(c.per_atom_pair_channels, name=f"{name}_single_to_pair_cond_col")(
        jax.nn.relu(keys_single_cond)
    )
    pair_act = row_act[:, :, None, :] + col_act[:, None, :, :]
    if trunk_pair_cond is not None:
        tpc = hm.Linear(
            c.per_atom_pair_channels, initializer=global_config.final_init, name=f"{name}_embed_trunk_pair_cond"
        )(
            hm.LayerNorm(
                use_fast_variance=False, create_offset=False, name=f"{name}_lnorm_trunk_pair_cond"
            )(trunk_pair_cond)
        )
        num_tokens = tpc.shape[0]
        t2q = batch.atom_cross_att.tokens_to_queries
        t2k = batch.atom_cross_att.tokens_to_keys
        tp2ap = atom_layout.GatherInfo(
            gather_idxs=num_tokens * t2q.gather_idxs[:, :, None] + t2k.gather_idxs[:, None, :],
            gather_mask=t2q.gather_mask[:, :, None] & t2k.gather_mask[:, None, :],
            input_shape=jnp.array((num_tokens, num_tokens)),
        )
        pair_act += atom_layout.convert(tp2ap, tpc, layout_axes=(-3, -2))

    queries_ref_pos = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, batch.ref_structure.positions, layout_axes=(-3, -2)
    )
    queries_ref_uid = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, batch.ref_structure.ref_space_uid, layout_axes=(-2, -1)
    )
    keys_ref_pos = atom_layout.convert(
        batch.atom_cross_att.queries_to_keys, queries_ref_pos, layout_axes=(-3, -2)
    )
    keys_ref_uid = atom_layout.convert(
        batch.atom_cross_att.queries_to_keys, queries_ref_uid, layout_axes=(-2, -1)
    )
    offsets_valid = queries_ref_uid[:, :, None] == keys_ref_uid[:, None, :]
    offsets = queries_ref_pos[:, :, None, :] - keys_ref_pos[:, None, :, :]
    pair_act += (
        hm.Linear(c.per_atom_pair_channels, name=f"{name}_embed_pair_offsets")(offsets)
        * offsets_valid[:, :, :, None]
    )
    sq_dists = jnp.sum(jnp.square(offsets), axis=-1)
    pair_act += (
        hm.Linear(c.per_atom_pair_channels, name=f"{name}_embed_pair_distances")(
            1.0 / (1.0 + sq_dists[:, :, :, None])
        )
        * offsets_valid[:, :, :, None]
    )
    pair_act += hm.Linear(c.per_atom_pair_channels, name=f"{name}_embed_pair_offsets_valid")(
        offsets_valid[:, :, :, None].astype(jnp.float32)
    )
    pair_act2 = hm.Linear(c.per_atom_pair_channels, initializer="relu", name=f"{name}_pair_mlp_1")(
        jax.nn.relu(pair_act)
    )
    pair_act2 = hm.Linear(c.per_atom_pair_channels, initializer="relu", name=f"{name}_pair_mlp_2")(
        jax.nn.relu(pair_act2)
    )
    pair_act += hm.Linear(
        c.per_atom_pair_channels, initializer=global_config.final_init, name=f"{name}_pair_mlp_3"
    )(jax.nn.relu(pair_act2))

    return atom_cross_attention.AtomCrossAttEncoderOutput(
        token_act=None,
        skip_connection=None,
        queries_mask=queries_mask,
        queries_single_cond=queries_single_cond.astype(jnp.bfloat16),
        keys_mask=keys_mask,
        keys_single_cond=keys_single_cond.astype(jnp.bfloat16),
        pair_cond=pair_act.astype(jnp.bfloat16),
    )


def _pallas_cross_att_transformer_call(
    self,
    queries_act,
    queries_mask,
    queries_to_keys,
    keys_mask,
    queries_single_cond,
    keys_single_cond,
    pair_cond,
    precomputed_pair_logits=None,
    only_pair_logits=False,
):
    """Hoistable + bit-exact compacted CrossAttTransformer for Atom encoder/decoder."""
    if only_pair_logits:
        pair_act = hm.LayerNorm(
            name="pair_input_layer_norm",
            use_fast_variance=True,
            create_offset=False,
        )(pair_cond)
        pair_logits = hm.Linear(
            (self.config.num_blocks, self.config.attention.num_head),
            name="pair_logits_projection",
        )(pair_act)
        return jnp.transpose(pair_logits, [3, 0, 4, 1, 2]).astype(jnp.bfloat16)

    def block(q_act, p_logits):
        k_act = atom_layout.convert(queries_to_keys, q_act, layout_axes=(-3, -2))
        q_act += dt_mod.cross_attention(
            x_q=q_act,
            x_k=k_act,
            mask_q=queries_mask,
            mask_k=keys_mask,
            config=self.config.attention,
            global_config=self.global_config,
            pair_logits=p_logits,
            single_cond_q=queries_single_cond,
            single_cond_k=keys_single_cond,
            name=self.name,
        )
        q_act += dt_mod.transition_block(
            q_act,
            self.config.num_intermediate_factor,
            self.global_config,
            queries_single_cond,
            name=self.name,
        )
        return q_act, None

    if precomputed_pair_logits is not None:
        HOOK_COUNTS["hoisted_atom_pair_logits"] += 1
        return hk.experimental.layer_stack(
            self.config.num_blocks, with_per_layer_inputs=True
        )(block)(queries_act, precomputed_pair_logits)[0]

    return _ORIG_CROSS_ATT_TRANS_CALL(
        self,
        queries_act,
        queries_mask,
        queries_to_keys,
        keys_mask,
        queries_single_cond,
        keys_single_cond,
        pair_cond,
    )


def _compact_q2k(q2k, S):
    """Slice GatherInfo queries_to_keys to first S active subsets with safe index clamp."""
    max_idx = S * 32 - 1
    idxs = jnp.minimum(q2k.gather_idxs[:S], max_idx)
    return atom_layout.GatherInfo(
        gather_idxs=idxs,
        gather_mask=q2k.gather_mask[:S],
        input_shape=jnp.array((S, 32)),
    )


def _fast_atom_encoder_step(
    token_atoms_act, static_enc, enc_transformer, enc_pair_logits, S, config, global_config, batch, name
):
    """Run ONLY the step-dependent part of atom_cross_att_encoder on S active subsets."""
    c = config
    num_subsets = static_enc.queries_mask.shape[0]
    queries_act_full = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries,
        token_atoms_act,
        layout_axes=(-3, -2),
    )
    queries_act = queries_act_full[:S]
    queries_act = hm.Linear(
        c.per_atom_channels,
        name=f"{name}_atom_positions_to_features",
    )(queries_act)
    q_mask_s = static_enc.queries_mask[:S]
    queries_act *= q_mask_s[..., None]
    queries_act += static_enc.queries_single_cond[:S]

    q2k_s = _compact_q2k(batch.atom_cross_att.queries_to_keys, S) if S < num_subsets else batch.atom_cross_att.queries_to_keys
    queries_act = enc_transformer(
        queries_act=queries_act,
        queries_mask=q_mask_s,
        queries_to_keys=q2k_s,
        keys_mask=static_enc.keys_mask[:S],
        queries_single_cond=static_enc.queries_single_cond[:S],
        keys_single_cond=static_enc.keys_single_cond[:S],
        pair_cond=None,
        precomputed_pair_logits=enc_pair_logits,
    )
    queries_act *= q_mask_s[..., None]
    skip_s = queries_act

    queries_act_proj = hm.Linear(
        c.per_token_channels, name=f"{name}_project_atom_features_for_aggr"
    )(queries_act)
    if S < num_subsets:
        queries_act_proj = jnp.pad(queries_act_proj, ((0, num_subsets - S), (0, 0), (0, 0)))
    token_atoms_out = atom_layout.convert(
        batch.atom_cross_att.queries_to_token_atoms,
        queries_act_proj,
        layout_axes=(-3, -2),
    )
    token_act = af3_utils.mask_mean(
        batch.predicted_structure_info.atom_mask[..., None],
        jax.nn.relu(token_atoms_out),
        axis=-2,
    )
    return token_act, skip_s


def _fast_atom_decoder_step(
    token_act, skip_s, static_enc, dec_transformer, dec_pair_logits, S, config, global_config, batch, name
):
    """Run atom_cross_att_decoder on S active subsets with hoisted dec_pair_logits."""
    c = config
    num_subsets = static_enc.queries_mask.shape[0]
    token_act = hm.Linear(
        c.per_atom_channels, name=f"{name}_project_token_features_for_broadcast"
    )(token_act)
    num_token, max_atoms_per_token = batch.atom_cross_att.queries_to_token_atoms.shape
    token_atom_act = jnp.broadcast_to(
        token_act[:, None, :], (num_token, max_atoms_per_token, c.per_atom_channels)
    )
    queries_act_full = atom_layout.convert(
        batch.atom_cross_att.token_atoms_to_queries, token_atom_act, layout_axes=(-3, -2)
    )
    q_mask_s = static_enc.queries_mask[:S]
    queries_act = (queries_act_full[:S] + skip_s) * q_mask_s[..., None]

    q2k_s = _compact_q2k(batch.atom_cross_att.queries_to_keys, S) if S < num_subsets else batch.atom_cross_att.queries_to_keys
    queries_act = dec_transformer(
        queries_act=queries_act,
        queries_mask=q_mask_s,
        queries_to_keys=q2k_s,
        keys_mask=static_enc.keys_mask[:S],
        queries_single_cond=static_enc.queries_single_cond[:S],
        keys_single_cond=static_enc.keys_single_cond[:S],
        pair_cond=None,
        precomputed_pair_logits=dec_pair_logits,
    )
    queries_act *= q_mask_s[..., None]
    queries_act = hm.LayerNorm(
        use_fast_variance=True, create_offset=False, name=f"{name}_atom_features_layer_norm"
    )(queries_act)
    queries_pos = hm.Linear(
        3, initializer=global_config.final_init, name=f"{name}_atom_features_to_position_update"
    )(queries_act)
    if S < num_subsets:
        queries_pos = jnp.pad(queries_pos, ((0, num_subsets - S), (0, 0), (0, 0)))
    return atom_layout.convert(
        batch.atom_cross_att.queries_to_token_atoms, queries_pos, layout_axes=(-3, -2)
    )


def _pallas_diffusion_head_call(
    self,
    positions_noisy,
    noise_level,
    batch,
    embeddings,
    use_conditioning,
    precomputed=None,
    only_hoist=False,
):
    sigma_data = dh_mod.SIGMA_DATA
    if only_hoist:
        with af3_utils.bfloat16_context():
            single_embedding = use_conditioning * embeddings["single"]
            pair_embedding = use_conditioning * embeddings["pair"]
            rel_features = af3_featurization.create_relative_encoding(
                seq_features=batch.token_features,
                max_relative_idx=32,
                max_relative_chain=2,
            ).astype(pair_embedding.dtype)
            features_2d = jnp.concatenate([pair_embedding, rel_features], axis=-1)
            pair_cond = hm.Linear(
                self.config.conditioning.pair_channel,
                name="pair_cond_initial_projection",
            )(
                hm.LayerNorm(
                    use_fast_variance=False,
                    create_offset=False,
                    name="pair_cond_initial_norm",
                )(features_2d)
            )
            for idx in range(2):
                pair_cond += dt_mod.transition_block(
                    pair_cond, 2, self.global_config, name=f"pair_transition_{idx}"
                )

            target_feat = embeddings["target_feat"]
            if getattr(dh_mod.DiffusionHead, "_ob0_pad_target_feat", False) and target_feat.shape[-1] == 447:
                target_feat = jnp.pad(target_feat, ((0, 0), (0, 2)))
            features_1d = jnp.concatenate([single_embedding, target_feat], axis=-1)
            single_cond_base = hm.LayerNorm(
                use_fast_variance=False,
                create_offset=False,
                name="single_cond_initial_norm",
            )(features_1d)
            single_cond_base = hm.Linear(
                self.config.conditioning.seq_channel,
                name="single_cond_initial_projection",
            )(single_cond_base)

            # Hoist step-invariant atom encoder conditioning ONCE
            static_enc = _hoist_atom_static_cond(
                trunk_single_cond=embeddings["single"],
                trunk_pair_cond=pair_cond,
                config=self.config,
                global_config=self.global_config,
                batch=batch,
                name="diffusion",
            )
            num_subsets = static_enc.queries_mask.shape[0]
            S = min(num_subsets, _ACTIVE_ATOM_SUBSETS) if _ACTIVE_ATOM_SUBSETS is not None else num_subsets
            self._rb_S = S
            self._rb_enc_trans = dt_mod.CrossAttTransformer(
                self.config.atom_transformer, self.global_config, name="diffusion_atom_transformer_encoder"
            )
            self._rb_dec_trans = dt_mod.CrossAttTransformer(
                self.config.atom_transformer, self.global_config, name="diffusion_atom_transformer_decoder"
            )
            enc_pair_logits = self._rb_enc_trans(
                None, None, None, None, None, None, static_enc.pair_cond[:S], only_pair_logits=True
            )
            dec_pair_logits = self._rb_dec_trans(
                None, None, None, None, None, None, static_enc.pair_cond[:S], only_pair_logits=True
            )
            # Hoist ALL 24-layer DiffTok pair_logits (6, 4, 16, L, L) ONCE and reuse the same Transformer instance
            self._rb_transformer = dt_mod.Transformer(self.config.transformer, self.global_config)
            all_pair_logits = self._rb_transformer(
                act=None,
                mask=None,
                single_cond=None,
                pair_cond=pair_cond.astype(jnp.bfloat16),
                only_pair_logits=True,
            )
            return single_cond_base.astype(jnp.bfloat16), static_enc, all_pair_logits, enc_pair_logits, dec_pair_logits

    HOOK_COUNTS["hoisted_v6_step"] += 1
    single_cond_base, static_enc, all_pair_logits, enc_pair_logits, dec_pair_logits = precomputed
    S = self._rb_S
    with af3_utils.bfloat16_context():
        noise_embedding = noise_level_embeddings.noise_embeddings(
            sigma_scaled_noise_level=noise_level / sigma_data
        )
        trunk_single_cond = single_cond_base + hm.Linear(
            self.config.conditioning.seq_channel,
            name="noise_embedding_initial_projection",
        )(
            hm.LayerNorm(
                use_fast_variance=True,
                create_offset=False,
                name="noise_embedding_initial_norm",
            )(noise_embedding)
        )
        for idx in range(2):
            trunk_single_cond += dt_mod.transition_block(
                trunk_single_cond, 2, self.global_config, name=f"single_transition_{idx}"
            )

        sequence_mask = batch.token_features.mask
        atom_mask = batch.predicted_structure_info.atom_mask
        act = (positions_noisy * atom_mask[..., None]) / jnp.sqrt(noise_level**2 + sigma_data**2)

        token_act, skip_s = _fast_atom_encoder_step(
            act, static_enc, self._rb_enc_trans, enc_pair_logits, S, self.config, self.global_config, batch, name="diffusion"
        )
        act = token_act.astype(jnp.bfloat16)
        act += hm.Linear(
            act.shape[-1],
            initializer=self.global_config.final_init,
            name="single_cond_embedding_projection",
        )(
            hm.LayerNorm(
                use_fast_variance=True,
                create_offset=False,
                name="single_cond_embedding_norm",
            )(trunk_single_cond)
        )

        act = self._rb_transformer(
            act=act.astype(jnp.bfloat16),
            single_cond=trunk_single_cond.astype(jnp.bfloat16),
            mask=jnp.asarray(sequence_mask, dtype=jnp.float32),
            pair_cond=None,
            precomputed_pair_logits=all_pair_logits,
        )
        act = hm.LayerNorm(
            use_fast_variance=True, create_offset=False, name="output_norm"
        )(act.astype(jnp.float32))

        position_update = _fast_atom_decoder_step(
            act, skip_s, static_enc, self._rb_dec_trans, dec_pair_logits, S, self.config, self.global_config, batch, name="diffusion"
        )
        skip_scaling = sigma_data**2 / (noise_level**2 + sigma_data**2)
        out_scaling = noise_level * sigma_data / jnp.sqrt(noise_level**2 + sigma_data**2)

    return (
        skip_scaling * positions_noisy + out_scaling * position_update
    ) * atom_mask[..., None]


class _PallasTransitionBlock(af3_modules.TransitionBlock):
    __call__ = _pallas_transition_call


class _PallasTriangleMultiplication(af3_modules.TriangleMultiplication):
    __call__ = _pallas_trimul_call


class _PallasTransformer(dt_mod.Transformer):
    __call__ = _pallas_transformer_call


class _PallasCrossAttTransformer(dt_mod.CrossAttTransformer):
    __call__ = _pallas_cross_att_transformer_call


class _PallasDiffusionHead(dh_mod.DiffusionHead):
    __call__ = _pallas_diffusion_head_call


_WRAPPED_PALLAS_TRANS = _PallasTransitionBlock.__call__
_WRAPPED_PALLAS_TRIMUL = _PallasTriangleMultiplication.__call__
_WRAPPED_PALLAS_TRANSFORMER = _PallasTransformer.__call__
_WRAPPED_PALLAS_CROSS_ATT_TRANS = _PallasCrossAttTransformer.__call__
_WRAPPED_PALLAS_DIFF_HEAD = _PallasDiffusionHead.__call__


def _pallas_sample_diffusion(self, batch, embeddings, *, sample_config):
    precomputed = self.diffusion_module(
        None, None, batch, embeddings, True, only_hoist=True
    )
    denoising_step = functools.partial(
        self.diffusion_module,
        batch=batch,
        embeddings=embeddings,
        use_conditioning=True,
        precomputed=precomputed,
    )
    return dh_mod.sample(
        denoising_step=denoising_step,
        batch=batch,
        key=hk.next_rng_key(),
        config=sample_config,
    )


def enable_pallas_tpu(enabled: bool = True):
    """Toggle Pallas Mosaic TPU v6e drop-in hooks on/off."""
    HOOK_COUNTS.clear()
    if enabled:
        tokamax.dot_product_attention = _pallas_dpa
        tokamax.gated_linear_unit = _pallas_glu
        af3_modules.TransitionBlock.__call__ = _WRAPPED_PALLAS_TRANS
        af3_modules.TriangleMultiplication.__call__ = _WRAPPED_PALLAS_TRIMUL
        dt_mod.self_attention = _bf16_self_attention
        dt_mod.cross_attention = _bf16_cross_attention
        dt_mod.adaptive_layernorm = _fast_adaptive_layernorm
        dt_mod.Transformer.__call__ = _WRAPPED_PALLAS_TRANSFORMER
        dt_mod.CrossAttTransformer.__call__ = _WRAPPED_PALLAS_CROSS_ATT_TRANS
        dh_mod.DiffusionHead.__call__ = _WRAPPED_PALLAS_DIFF_HEAD
        af3_model_mod.Model._sample_diffusion = _pallas_sample_diffusion
    else:
        tokamax.dot_product_attention = _ORIG_DPA
        tokamax.gated_linear_unit = _ORIG_GLU
        af3_modules.TransitionBlock.__call__ = _ORIG_TRANS_CALL
        af3_modules.TriangleMultiplication.__call__ = _ORIG_TRIMUL_CALL
        dt_mod.self_attention = _ORIG_SELF_ATTN
        dt_mod.cross_attention = _ORIG_CROSS_ATTN
        dt_mod.adaptive_layernorm = _ORIG_ADAPTIVE_LN
        dt_mod.Transformer.__call__ = _ORIG_TRANSFORMER_CALL
        dt_mod.CrossAttTransformer.__call__ = _ORIG_CROSS_ATT_TRANS_CALL
        dh_mod.DiffusionHead.__call__ = _ORIG_DIFF_HEAD_CALL
        af3_model_mod.Model._sample_diffusion = _ORIG_SAMPLE_DIFFUSION

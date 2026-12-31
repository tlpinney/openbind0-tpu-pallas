"""
Numerical parity tests for sublane-sum LayerNorm Pallas kernels (`_pallas_swiglu_w2`
and `_pallas_trimul_fused_128`) using `pl.pallas_call(..., interpret=True)` on JAX CPU.

Skips cleanly when real JAX is not installed so `python3 -m unittest discover -s tests`
remains zero-dependency in stub-only environments.
"""
import os
import sys
import types
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _try_import_real_jax():
    try:
        import jax
        import jax.numpy as jnp
        import numpy as np

        if not hasattr(jax, "lax"):
            return None, None, None
        return jax, jnp, np
    except Exception:
        return None, None, None


def _import_af3_tpu_pallas_with_real_jax():
    """Import af3_tpu_pallas using real JAX while stubbing haiku/tokamax/alphafold3 if absent."""
    if "haiku" not in sys.modules:
        hk_stub = types.ModuleType("haiku")
        hk_stub.Params = dict
        hk_stub.Module = object
        sys.modules["haiku"] = hk_stub
    if "tokamax" not in sys.modules:
        tk_stub = types.ModuleType("tokamax")
        tk_stub.dot_product_attention = lambda *a, **k: None
        tk_stub.gated_linear_unit = lambda *a, **k: None
        sys.modules["tokamax"] = tk_stub
    if "alphafold3" not in sys.modules:
        for mod_name in (
            "alphafold3",
            "alphafold3.model",
            "alphafold3.model.atom_layout",
            "alphafold3.model.atom_layout.atom_layout",
            "alphafold3.model.model",
            "alphafold3.model.components",
            "alphafold3.model.components.haiku_modules",
            "alphafold3.model.components.utils",
            "alphafold3.model.network",
            "alphafold3.model.network.atom_cross_attention",
            "alphafold3.model.network.diffusion_head",
            "alphafold3.model.network.diffusion_transformer",
            "alphafold3.model.network.featurization",
            "alphafold3.model.network.modules",
            "alphafold3.model.network.noise_level_embeddings",
        ):
            sys.modules[mod_name] = types.ModuleType(mod_name)
        sys.modules["alphafold3.model"].atom_layout = sys.modules["alphafold3.model.atom_layout"]
        sys.modules["alphafold3.model.atom_layout"].atom_layout = sys.modules["alphafold3.model.atom_layout.atom_layout"]
        sys.modules["alphafold3.model"].model = sys.modules["alphafold3.model.model"]
        sys.modules["alphafold3.model.components"].haiku_modules = sys.modules["alphafold3.model.components.haiku_modules"]
        sys.modules["alphafold3.model.components"].utils = sys.modules["alphafold3.model.components.utils"]
        sys.modules["alphafold3.model.network"].atom_cross_attention = sys.modules["alphafold3.model.network.atom_cross_attention"]
        sys.modules["alphafold3.model.network"].diffusion_head = sys.modules["alphafold3.model.network.diffusion_head"]
        sys.modules["alphafold3.model.network"].diffusion_transformer = sys.modules["alphafold3.model.network.diffusion_transformer"]
        sys.modules["alphafold3.model.network"].featurization = sys.modules["alphafold3.model.network.featurization"]
        sys.modules["alphafold3.model.network"].modules = sys.modules["alphafold3.model.network.modules"]
        sys.modules["alphafold3.model.network"].noise_level_embeddings = sys.modules["alphafold3.model.network.noise_level_embeddings"]
        sys.modules["alphafold3.model.model"].Model = type("Model", (), {"_sample_diffusion": None})
        sys.modules["alphafold3.model.network.diffusion_head"].DiffusionHead = type("DH", (), {"__call__": None})
        sys.modules["alphafold3.model.network.diffusion_transformer"].self_attention = None
        sys.modules["alphafold3.model.network.diffusion_transformer"].cross_attention = None
        sys.modules["alphafold3.model.network.diffusion_transformer"].adaptive_layernorm = None
        sys.modules["alphafold3.model.network.diffusion_transformer"].Transformer = type("T", (), {"__call__": None})
        sys.modules["alphafold3.model.network.diffusion_transformer"].CrossAttTransformer = type("CT", (), {"__call__": None})
        sys.modules["alphafold3.model.network.modules"].TransitionBlock = type("TB", (), {"__call__": None})
        sys.modules["alphafold3.model.network.modules"].TriangleMultiplication = type("TM", (), {"__call__": None})

    import af3_tpu_pallas
    return af3_tpu_pallas


class TestSublaneLNParity(unittest.TestCase):
    def setUp(self):
        self.jax, self.jnp, self.np = _try_import_real_jax()
        if self.jax is None:
            self.skipTest("requires real JAX")
        self.mod = _import_af3_tpu_pallas_with_real_jax()

    def _ref_layernorm(self, x, scale, offset, eps=1e-5):
        jnp = self.jnp
        xf = x.astype(jnp.float32)
        mu = jnp.mean(xf, axis=-1, keepdims=True)
        var = jnp.mean((xf - mu) ** 2, axis=-1, keepdims=True)
        return ((xf - mu) * self.jax.lax.rsqrt(var + eps) * scale + offset).astype(jnp.bfloat16)

    def test_swiglu_w2_fused_sublane_ln_parity(self):
        jax, jnp, np = self.jax, self.jnp, self.np
        rng = np.random.default_rng(0)
        L, C, H_mid = 64, 128, 512  # M = 4096 (divisible by BM=2048)
        x = jnp.asarray(rng.standard_normal((L, L, C)).astype(np.float32), dtype=jnp.bfloat16)
        w1a = jnp.asarray((rng.standard_normal((C, H_mid)) * 0.05).astype(np.float32), dtype=jnp.bfloat16)
        w1b = jnp.asarray((rng.standard_normal((C, H_mid)) * 0.05).astype(np.float32), dtype=jnp.bfloat16)
        w2 = jnp.asarray((rng.standard_normal((H_mid, C)) * 0.05).astype(np.float32), dtype=jnp.bfloat16)
        ln_scale = jnp.asarray((1.0 + 0.2 * rng.standard_normal((C,))).astype(np.float32))
        ln_offset = jnp.asarray((0.1 * rng.standard_normal((C,))).astype(np.float32))

        xn = self._ref_layernorm(x, ln_scale, ln_offset)
        a = jax.lax.dot(xn.reshape(-1, C), w1a, preferred_element_type=jnp.float32)
        b = jax.lax.dot(xn.reshape(-1, C), w1b, preferred_element_type=jnp.float32)
        sw = (jax.nn.silu(a) * b).astype(jnp.bfloat16)
        ref = jax.lax.dot(sw, w2, preferred_element_type=jnp.float32).astype(jnp.bfloat16).reshape(L, L, C)

        got = self.mod._pallas_swiglu_w2(
            x, w1a, w1b, w2, ln_scale=ln_scale, ln_offset=ln_offset, interpret=True
        )
        diff = jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32))
        max_abs = float(jnp.max(diff))
        mean_abs = float(jnp.mean(diff))
        ref_max = float(jnp.max(jnp.abs(ref.astype(jnp.float32))))
        self.assertLess(mean_abs, 1e-4, f"TransitionBlock sublane-LN mean_abs={mean_abs:.6e}")
        self.assertLess(max_abs / max(ref_max, 1.0), 1e-2, f"TransitionBlock sublane-LN max_abs={max_abs:.6f}")

        # Verify backwards-compatible unfused caller path (ln_scale=None)
        got_unfused = self.mod._pallas_swiglu_w2(xn, w1a, w1b, w2, interpret=True)
        diff_u = jnp.abs(got_unfused.astype(jnp.float32) - ref.astype(jnp.float32))
        self.assertLess(float(jnp.mean(diff_u)), 1e-4)

    def test_trimul_fused_sublane_ln_pre_and_post_parity(self):
        jax, jnp, np = self.jax, self.jnp, self.np
        rng = np.random.default_rng(1)
        L, C = 64, 128  # N2 = 4096 (divisible by BN=2048)
        x = jnp.asarray(rng.standard_normal((L, L, C)).astype(np.float32), dtype=jnp.bfloat16)
        mask = jnp.asarray((rng.random((L, L)) > 0.1).astype(np.float32))
        w_all = jnp.asarray((rng.standard_normal((C, 640)) * 0.08).astype(np.float32), dtype=jnp.bfloat16)
        w_out = jnp.asarray((rng.standard_normal((C, C)) * 0.08).astype(np.float32), dtype=jnp.bfloat16)
        ln_scale = jnp.asarray((1.0 + 0.2 * rng.standard_normal((C,))).astype(np.float32))
        ln_offset = jnp.asarray((0.1 * rng.standard_normal((C,))).astype(np.float32))
        cn_scale = jnp.asarray((1.0 + 0.2 * rng.standard_normal((C,))).astype(np.float32))
        cn_offset = jnp.asarray((0.1 * rng.standard_normal((C,))).astype(np.float32))

        for eq in ("cik,cjk->cij", "ckj,cki->cij"):
            # Reference matching the exact INT8 contraction + FP32 LayerNorms
            xn = self._ref_layernorm(x, ln_scale, ln_offset)
            p5 = jax.lax.dot(xn.reshape(-1, C), w_all, preferred_element_type=jnp.float32)
            mf = mask.reshape(-1, 1)
            a = (p5[:, 0:128] * jax.nn.sigmoid(p5[:, 128:256]) * mf).T.astype(jnp.bfloat16).reshape(C, L, L)
            b = (p5[:, 256:384] * jax.nn.sigmoid(p5[:, 384:512]) * mf).T.astype(jnp.bfloat16).reshape(C, L, L)
            og = jax.nn.sigmoid(p5[:, 512:640]).astype(jnp.bfloat16)

            sa = jnp.maximum(jnp.max(jnp.abs(a.astype(jnp.float32))), 1e-6) / 127.0
            sb = jnp.maximum(jnp.max(jnp.abs(b.astype(jnp.float32))), 1e-6) / 127.0
            aq = jnp.round(a.astype(jnp.float32) / sa).astype(jnp.int8)
            bq = jnp.round(b.astype(jnp.float32) / sb).astype(jnp.int8)
            if eq == "cik,cjk->cij":
                c_i32 = jax.lax.dot_general(aq, bq, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.int32)
            else:
                c_i32 = jax.lax.dot_general(bq, aq, (((1,), (1,)), ((0,), (0,))), preferred_element_type=jnp.int32)
            c = (c_i32.astype(jnp.float32) * (sa * sb)).astype(jnp.bfloat16).reshape(C, -1).T
            cn = self._ref_layernorm(c, cn_scale, cn_offset)
            out = jax.lax.dot(cn, w_out, preferred_element_type=jnp.float32)
            ref = (out * og.astype(jnp.float32)).astype(jnp.bfloat16).reshape(L, L, C)

            got = self.mod._pallas_trimul_fused_128(
                x, mask, w_all, w_out, cn_scale, cn_offset, eq,
                ln_scale=ln_scale, ln_offset=ln_offset, interpret=True,
            )
            diff = jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32))
            max_abs = float(jnp.max(diff))
            mean_abs = float(jnp.mean(diff))
            ref_max = float(jnp.max(jnp.abs(ref.astype(jnp.float32))))
            self.assertLess(mean_abs, 1e-4, f"TriMul ({eq}) sublane-LN mean_abs={mean_abs:.6e}")
            self.assertLess(max_abs / max(ref_max, 1.0), 1e-2, f"TriMul ({eq}) sublane-LN max_abs={max_abs:.6f}")

            # Verify backwards-compatible unfused caller path (ln_scale=None)
            got_u = self.mod._pallas_trimul_fused_128(
                xn, mask, w_all, w_out, cn_scale, cn_offset, eq, interpret=True,
            )
            diff_u = jnp.abs(got_u.astype(jnp.float32) - ref.astype(jnp.float32))
            self.assertLess(float(jnp.mean(diff_u)), 1e-4)


if __name__ == "__main__":
    unittest.main()

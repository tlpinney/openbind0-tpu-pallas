"""
Numerical regression test for per-channel (C, 1, 1) INT8 TriMul contraction
using real JAX when installed.

Isolated from the stubbed `test_openbind0_tpu.py` suite so standard
`python3 -m unittest discover -s tests` runs both the stubbed tests and this
real-JAX check without `sys.modules` interference regardless of discovery order.
"""
import importlib.machinery
import os
import subprocess
import sys
import types
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run_real_jax_int8_check():
    import jax.numpy as jnp
    import numpy as np

    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)

    # Stub only haiku/tokamax/alphafold3 if absent, keeping real jax and numpy.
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

    rng = np.random.default_rng(0)
    C, L = 4, 16
    a = rng.standard_normal((C, L, L)).astype(np.float32)
    b = rng.standard_normal((C, L, L)).astype(np.float32)
    # Channel 0 is 200x larger than channel 1: per-tensor INT8 destroys channel 1,
    # while per-channel (C, 1, 1) INT8 preserves every channel independently.
    a[0] *= 200.0
    b[0] *= 200.0
    a[1] *= 0.25
    b[1] *= 0.25
    a_j, b_j = jnp.asarray(a), jnp.asarray(b)

    for eq in ("cik,cjk->cij", "ckj,cki->cij"):
        ref = np.asarray(jnp.einsum(eq, a_j, b_j))
        got = np.asarray(af3_tpu_pallas._int8_trimul_contract(a_j, b_j, eq))
        for ch in range(C):
            rel_err = float(np.linalg.norm(got[ch] - ref[ch]) / (np.linalg.norm(ref[ch]) + 1e-8))
            assert rel_err < 0.02, f"eq={eq} ch={ch} rel_err={rel_err:.4f}"


class TestInt8TriMulJAX(unittest.TestCase):
    def test_int8_trimul_contract_per_channel_preserves_small_channels(self):
        if importlib.machinery.PathFinder.find_spec("jax") is None:
            self.skipTest("requires real JAX")
        # Run in a clean subprocess so importing real JAX never collides with
        # stubbed `sys.modules["jax"]` in `test_openbind0_tpu.py` under `unittest discover`.
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--run-direct"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Real-JAX INT8 check failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}",
        )


if __name__ == "__main__":
    if "--run-direct" in sys.argv:
        _run_real_jax_int8_check()
    else:
        unittest.main()

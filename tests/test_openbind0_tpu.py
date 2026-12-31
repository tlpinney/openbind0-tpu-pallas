"""
Regression tests for openbind0-tpu-pallas covering all 6 review findings:
  1. AF3 feature dict compatibility (seq_mask / aatype, not token_mask)
  2. Strictly-increasing bucket selection across 1152, 1153, 1408, 1536 + oversized rejection
  3. Separate featurise_ms / infer_ms / e2e_ms timing reporting
  4. Multi-seed inference pairing each featurised example with its requested rng_seed
  5. Best sample selection by ranking_score (handling NaN safely, never taking sample 0 blindly)
  6. Malformed checkpoint rejection (truncated header, truncated buffer, missing int8 __q_scale)

Runs locally with stdlib unittest (mocks jax/haiku/alphafold3 when not installed).
"""
import math
import os
import struct
import sys
import tempfile
import types
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _install_stubs():
    """Install lightweight stubs for numpy/jax/haiku/tokamax/alphafold3 when absent."""
    if "numpy" not in sys.modules:
        import array

        class _FakeArray:
            def __init__(self, data, shape=None, dtype="float32"):
                self._data = list(data)
                self.shape = shape if shape is not None else (len(self._data),)
                self.dtype = dtype

            def astype(self, dt):
                return _FakeArray([float(x) for x in self._data], self.shape, dt)

            def reshape(self, *shape):
                if len(shape) == 1 and isinstance(shape[0], tuple):
                    shape = shape[0]
                return _FakeArray(self._data, shape, self.dtype)

            def __getitem__(self, idx):
                if isinstance(idx, slice):
                    if len(self.shape) == 2:
                        rows, cols = self.shape
                        row_indices = range(*idx.indices(rows))
                        out = []
                        for r in row_indices:
                            out.extend(self._data[r * cols : (r + 1) * cols])
                        return _FakeArray(out, (len(row_indices), cols), self.dtype)
                    sub = self._data[idx]
                    return _FakeArray(sub, (len(sub),), self.dtype)
                if isinstance(idx, _FakeArray):
                    # 2D row indexing sc_2d[row_idx]
                    rows, cols = self.shape
                    out = []
                    for r in idx._data:
                        r = int(r)
                        out.extend(self._data[r * cols : (r + 1) * cols])
                    return _FakeArray(out, (len(idx._data), cols), self.dtype)
                return self._data[idx]

            def __mul__(self, other):
                if isinstance(other, _FakeArray):
                    return _FakeArray([a * b for a, b in zip(self._data, other._data)], self.shape, self.dtype)
                return _FakeArray([a * other for a in self._data], self.shape, self.dtype)

            def __floordiv__(self, other):
                return _FakeArray([int(a) // other for a in self._data], self.shape, self.dtype)

            def __gt__(self, other):
                return _FakeArray([1 if a > other else 0 for a in self._data], self.shape, "bool")

            def __ge__(self, other):
                return _FakeArray([1 if a >= other else 0 for a in self._data], self.shape, "bool")

            def __le__(self, other):
                return _FakeArray([1 if a <= other else 0 for a in self._data], self.shape, "bool")

            def __and__(self, other):
                return _FakeArray([bool(a) and bool(b) for a, b in zip(self._data, other._data)], self.shape, "bool")

            def tolist(self):
                if len(self.shape) == 2:
                    r, c = self.shape
                    return [self._data[i * c : (i + 1) * c] for i in range(r)]
                return list(self._data)

        np_stub = types.ModuleType("numpy")
        np_stub.int8 = "int8"
        np_stub.float16 = "float16"
        np_stub.float32 = "float32"
        np_stub.float64 = "float64"
        np_stub.uint16 = "uint16"
        np_stub.uint32 = "uint32"
        np_stub.isfinite = lambda x: math.isfinite(float(x))
        np_stub.prod = lambda s: math.prod(s) if len(s) else 1
        np_stub.sum = lambda x: sum(x._data) if isinstance(x, _FakeArray) else sum(x)
        np_stub.mean = lambda xs: sum(xs) / len(xs)
        np_stub.arange = lambda n: _FakeArray(range(n), (n,), "int32")
        np_stub.minimum = lambda a, b: _FakeArray([min(x, b) for x in a._data], a.shape, a.dtype)
        def _asarray(x, dtype=None):
            if isinstance(x, _FakeArray):
                return x
            if isinstance(x, (list, tuple)) and x and isinstance(x[0], (list, tuple)):
                rows, cols = len(x), len(x[0])
                flat = [v for row in x for v in row]
                return _FakeArray(flat, (rows, cols), dtype=dtype)
            return _FakeArray(x if isinstance(x, (list, tuple)) else [x], dtype=dtype)

        np_stub.asarray = _asarray

        def _frombuffer(buf, dtype):
            if dtype == "int8":
                a = array.array("b")
                a.frombytes(buf)
                return _FakeArray(a, (len(a),), "int8")
            if dtype == "float32":
                a = array.array("f")
                a.frombytes(buf[: (len(buf) // 4) * 4])
                return _FakeArray(a, (len(a),), "float32")
            raise ValueError(dtype)

        np_stub.frombuffer = _frombuffer
        sys.modules["numpy"] = np_stub

    if "jax" not in sys.modules:
        jax_stub = types.ModuleType("jax")
        jnp_stub = types.ModuleType("jax.numpy")
        jnp_stub.bfloat16 = "bfloat16"
        jnp_stub.float32 = "float32"
        jnp_stub.int8 = "int8"
        jnp_stub.int32 = "int32"
        jnp_stub.asarray = lambda x, dtype=None: x
        jnp_stub.array = lambda x, dtype=None: x
        jnp_stub.minimum = sys.modules["numpy"].minimum
        jax_stub.numpy = jnp_stub
        jax_stub.devices = lambda: ["FakeTPU:0"]
        jax_stub.block_until_ready = lambda x: x
        jax_stub.device_put = lambda x, dev=None: x
        jax_stub.jit = lambda fn, device=None: fn
        jax_stub.random = types.SimpleNamespace(PRNGKey=lambda s: ("PRNGKey", int(s)))
        jax_stub.tree_util = types.SimpleNamespace(
            tree_map=lambda f, x: {k: f(v) for k, v in x.items()} if isinstance(x, dict) else f(x)
        )
        jax_stub.nn = types.SimpleNamespace(swish=lambda x: x, silu=lambda x: x, sigmoid=lambda x: x)

        exp_stub = types.ModuleType("jax.experimental")
        pallas_stub = types.ModuleType("jax.experimental.pallas")
        tpu_stub = types.ModuleType("jax.experimental.pallas.tpu")
        exp_stub.pallas = pallas_stub
        pallas_stub.tpu = tpu_stub
        sys.modules["jax"] = jax_stub
        sys.modules["jax.numpy"] = jnp_stub
        sys.modules["jax.experimental"] = exp_stub
        sys.modules["jax.experimental.pallas"] = pallas_stub
        sys.modules["jax.experimental.pallas.tpu"] = tpu_stub

    if "haiku" not in sys.modules:
        hk_stub = types.ModuleType("haiku")
        hk_stub.Params = dict
        hk_stub.Module = object
        hk_stub.transform = lambda fn: types.SimpleNamespace(apply=lambda params, rng, batch: fn(batch))
        sys.modules["haiku"] = hk_stub

    if "tokamax" not in sys.modules:
        tk_stub = types.ModuleType("tokamax")
        tk_stub.dot_product_attention = lambda *a, **k: None
        tk_stub.gated_linear_unit = lambda *a, **k: None
        sys.modules["tokamax"] = tk_stub

    if "alphafold3" not in sys.modules:
        for mod_name in (
            "alphafold3",
            "alphafold3.common",
            "alphafold3.common.folding_input",
            "alphafold3.constants",
            "alphafold3.constants.chemical_components",
            "alphafold3.data",
            "alphafold3.data.featurisation",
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

        sys.modules["alphafold3.common"].folding_input = sys.modules["alphafold3.common.folding_input"]
        sys.modules["alphafold3.constants"].chemical_components = sys.modules["alphafold3.constants.chemical_components"]
        sys.modules["alphafold3.data"].featurisation = sys.modules["alphafold3.data.featurisation"]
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

        sys.modules["alphafold3.model.atom_layout.atom_layout"].GatherInfo = (
            lambda gather_idxs, gather_mask, input_shape: types.SimpleNamespace(
                gather_idxs=gather_idxs, gather_mask=gather_mask, input_shape=input_shape
            )
        )
        sys.modules["alphafold3.model.model"].Model = type("Model", (), {"_sample_diffusion": lambda self, *a, **k: None})
        sys.modules["alphafold3.model.components.utils"].remove_invalidly_typed_feats = lambda b: b
        dh = sys.modules["alphafold3.model.network.diffusion_head"]
        dh.SIGMA_DATA = 16.0
        dh.DiffusionHead = type(
            "DiffusionHead",
            (),
            {
                "_conditioning": lambda self, batch, embeddings, noise_level: None,
                "__call__": lambda self, *a, **k: None,
            },
        )
        dt = sys.modules["alphafold3.model.network.diffusion_transformer"]
        dt.self_attention = lambda *a, **k: None
        dt.cross_attention = lambda *a, **k: None
        dt.adaptive_layernorm = lambda *a, **k: None
        dt.Transformer = type("Transformer", (), {"__call__": lambda self, *a, **k: None})
        dt.CrossAttTransformer = type("CrossAttTransformer", (), {"__call__": lambda self, *a, **k: None})
        mods = sys.modules["alphafold3.model.network.modules"]
        mods.TransitionBlock = type("TransitionBlock", (), {"__call__": lambda self, act, broadcast_dim=0: act})
        mods.TriangleMultiplication = type("TriangleMultiplication", (), {"__call__": lambda self, act, mask: act})


_install_stubs()

import af3_tpu_pallas  # noqa: E402
import server  # noqa: E402


def _pack_record(scope: str, name: str, dtype: str, shape: tuple[int, ...], buf: bytes) -> bytes:
    s_b, n_b, d_b = scope.encode(), name.encode(), dtype.encode()
    hdr = struct.pack("<5I", len(s_b), len(n_b), len(d_b), len(shape), len(buf))
    sh_b = struct.pack(f"<{len(shape)}I", *shape) if shape else b""
    return hdr + s_b + n_b + d_b + sh_b + buf


class TestOpenBind0TPU(unittest.TestCase):
    # Finding 1: Feature dictionary compatibility (seq_mask / aatype, not token_mask)
    def test_extract_bucket_size_uses_seq_mask_and_aatype(self):
        fake_256 = types.SimpleNamespace(shape=(256,))
        self.assertEqual(server.extract_bucket_size({"seq_mask": fake_256}), 256)
        self.assertEqual(server.extract_bucket_size({"aatype": fake_256}), 256)
        with self.assertRaises(KeyError):
            server.extract_bucket_size({"unrelated": fake_256})

    # Finding 2: Strictly increasing buckets across 1152, 1153, 1408, 1536 + oversized rejection
    def test_bucket_boundaries_strictly_increasing(self):
        self.assertEqual(list(server.SUPPORTED_BUCKETS), sorted(set(server.SUPPORTED_BUCKETS)))
        for length in (1, 200, 1152, 1153, 1408, 1536):
            buckets = server.select_buckets_for_length(length)
            self.assertGreaterEqual(buckets[0], length)
            self.assertEqual(buckets, sorted(set(buckets)))
            self.assertTrue(all(a < b for a, b in zip(buckets, buckets[1:])))
        with self.assertRaises(ValueError):
            server.select_buckets_for_length(1537)

    # Finding 5: Best sample selection by ranking_score (ignoring NaN, not blindly taking index 0)
    def test_select_best_result_by_ranking_score(self):
        def _mk(score, label):
            return types.SimpleNamespace(metadata={"ranking_score": score}, label=label)

        results = [_mk(0.10, "s0"), _mk(float("nan"), "s1"), _mk(0.92, "s2"), _mk(0.45, "s3")]
        best = af3_tpu_pallas.select_best_result(results)
        self.assertEqual(best.label, "s2")
        with self.assertRaises(ValueError):
            af3_tpu_pallas.select_best_result([])
        with self.assertRaises(ValueError):
            af3_tpu_pallas.select_best_result([_mk(float("nan"), "bad0"), _mk(float("inf"), "bad1")])

    # Findings 1, 3, 4, 5 end-to-end on mocked WarmOpenBind0Engine.fold_json
    def test_multi_seed_inference_ranking_and_timings(self):
        seen_rng_keys = []
        seen_buckets = []

        fi_mod = sys.modules["alphafold3.common.folding_input"]
        cc_mod = sys.modules["alphafold3.constants.chemical_components"]
        feat_mod = sys.modules["alphafold3.data.featurisation"]
        m_mod = sys.modules["alphafold3.model.model"]

        fi_mod.Input = types.SimpleNamespace(
            from_json=lambda raw: types.SimpleNamespace(
                name="multi_seed_test", user_ccd=None, rng_seeds=[42, 88]
            )
        )
        cc_mod.Ccd = lambda user_ccd=None: None

        def _fake_featurise(fold_input, buckets, ccd, verbose=False):
            seen_buckets.append(list(buckets))
            # Verify buckets passed to AF3 are strictly increasing
            assert all(a < b for a, b in zip(buckets, buckets[1:]))
            b256 = types.SimpleNamespace(shape=(256,))
            return [{"seq_mask": b256, "seed_tag": 42}, {"seq_mask": b256, "seed_tag": 88}]

        feat_mod.featurise_input = _fake_featurise

        def _fake_get_inf(batch, result, target_name):
            seed_tag = batch["seed_tag"]
            if seed_tag == 42:
                # Nonfinite seed must be sanitized to None in strict JSON (allow_nan=False)
                scores = [float("nan"), float("nan")]
            else:
                scores = [0.30, 0.91]
            out = []
            for idx, sc in enumerate(scores):
                plddt_val = 50.0 if not math.isfinite(sc) else sc * 100.0
                cif = f"ATOM 1 N ALA A 1 0 0 0 1 0.0 0.0 0.0 1 {plddt_val:.2f}\n# seed={seed_tag} sample={idx}\n"
                out.append(
                    types.SimpleNamespace(
                        metadata={"ranking_score": sc, "ptm": sc},
                        predicted_structure=types.SimpleNamespace(to_mmcif=lambda c=cif: c),
                    )
                )
            return out

        m_mod.Model = types.SimpleNamespace(get_inference_result=_fake_get_inf)

        engine = object.__new__(server.WarmOpenBind0Engine)
        engine.dev = "FakeTPU:0"
        engine.recycles = 10
        engine.samples = 2
        engine.use_pallas = True
        engine.compiled_buckets = set()

        def _fake_apply(rng, batch):
            seen_rng_keys.append(rng)
            return {"ok": 1.0}

        engine.apply_jit = _fake_apply

        out = engine.fold_json('{"name": "multi_seed_test", "modelSeeds": [42, 88]}')
        # Verify strict JSON serialization succeeds with allow_nan=False
        import json
        serialized = json.dumps(out, allow_nan=False)
        self.assertNotIn("NaN", serialized)
        self.assertIsNone(out["seeds"][0]["ranking_score"])
        self.assertIsNone(out["seeds"][0]["ptm"])
        self.assertAlmostEqual(out["seeds"][1]["ranking_score"], 0.91, places=5)
        self.assertEqual(seen_rng_keys, [("PRNGKey", 42), ("PRNGKey", 88)])
        self.assertEqual(out["bucket"], 256)
        self.assertAlmostEqual(out["ranking_score"], 0.91, places=5)
        self.assertIn("seed=88 sample=1", out["cif"])
        self.assertEqual(len(out["seeds"]), 2)
        self.assertIn("featurise_ms", out)
        self.assertIn("infer_ms", out)
        self.assertIn("e2e_ms", out)
        self.assertGreaterEqual(out["e2e_ms"], out["infer_ms"])

    # Finding 6: Malformed checkpoints rejected explicitly
    def test_weight_loader_rejects_malformed_and_missing_scale(self):
        with tempfile.TemporaryDirectory() as td:
            # (a) Truncated 12-byte header
            p_trunc_hdr = os.path.join(td, "trunc_hdr.bin")
            with open(p_trunc_hdr, "wb") as f:
                f.write(b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c")
            with self.assertRaises(ValueError):
                af3_tpu_pallas.load_openbind0_haiku_params(p_trunc_hdr)

            # (b) Truncated buffer payload
            p_trunc_buf = os.path.join(td, "trunc_buf.bin")
            rec = _pack_record("s", "w", "float32", (4,), b"\x00" * 16)
            with open(p_trunc_buf, "wb") as f:
                f.write(rec[:-4])
            with self.assertRaises(ValueError):
                af3_tpu_pallas.load_openbind0_haiku_params(p_trunc_buf)

            # (c) int8 weight missing __q_scale
            p_no_scale = os.path.join(td, "no_scale.bin")
            with open(p_no_scale, "wb") as f:
                f.write(_pack_record("s", "w", "int8", (2, 2), bytes([10, 20, 30, 40])))
            with self.assertRaises(ValueError):
                af3_tpu_pallas.load_openbind0_haiku_params(p_no_scale)

            # (d) int8 weight with non-float32 scale dtype (e.g. int32) rejected
            p_bad_sc_dt = os.path.join(td, "bad_sc_dt.bin")
            with open(p_bad_sc_dt, "wb") as f:
                f.write(_pack_record("s", "w", "int8", (2, 2), bytes([2, 4, 6, 8])))
                f.write(_pack_record("s", "w__q_scale", "int32", (2,), struct.pack("<2i", 1, 2)))
            with self.assertRaises(ValueError):
                af3_tpu_pallas.load_openbind0_haiku_params(p_bad_sc_dt)

            # (e) int8 weight with incompatible scale shape rejected
            p_bad_sc_sh = os.path.join(td, "bad_sc_sh.bin")
            with open(p_bad_sc_sh, "wb") as f:
                f.write(_pack_record("s", "w", "int8", (2, 2), bytes([2, 4, 6, 8])))
                f.write(_pack_record("s", "w__q_scale", "float32", (3,), struct.pack("<3f", 1.0, 2.0, 3.0)))
            with self.assertRaises(ValueError):
                af3_tpu_pallas.load_openbind0_haiku_params(p_bad_sc_sh)

            # (f) Valid int8 + float32 __q_scale loads cleanly with exact nested 2D values
            p_ok = os.path.join(td, "valid.bin")
            sc_bytes = struct.pack("<2f", 0.5, 2.0)
            with open(p_ok, "wb") as f:
                f.write(_pack_record("s", "w", "int8", (2, 2), bytes([2, 4, 6, 8])))
                f.write(_pack_record("s", "w__q_scale", "float32", (2,), sc_bytes))
            params = af3_tpu_pallas.load_openbind0_haiku_params(p_ok)
            self.assertEqual(params["s"]["w"].tolist(), [[1.0, 8.0], [3.0, 16.0]])

    def test_compute_active_atom_subsets_keys(self):
        # Upstream AF3 featurisation exports 'pred_dense_atom_mask' and 'ref_mask'
        mask_1800 = [1] * 1800 + [0] * 200
        self.assertEqual(
            af3_tpu_pallas.compute_active_atom_subsets({"pred_dense_atom_mask": mask_1800}),
            64,
        )
        self.assertEqual(
            af3_tpu_pallas.compute_active_atom_subsets({"ref_mask": [1] * 5400}),
            176,
        )
        self.assertEqual(
            af3_tpu_pallas.compute_active_atom_subsets({"atom_mask": [1] * 100}),
            16,
        )
        self.assertIsNone(af3_tpu_pallas.compute_active_atom_subsets({"pred_dense_atom_mask": [0, 0]}))
        self.assertIsNone(af3_tpu_pallas.compute_active_atom_subsets({}))

    def test_compact_q2k_masks_clamped_out_of_range_indices(self):
        # S=2 -> max valid atom index is 63. Indices > 63 are clamped to 63 and masked False.
        np = sys.modules["numpy"]
        raw_idxs = np.asarray([[0, 63, 70, -1], [10, 64, 95, 31], [1, 2, 3, 4]])
        raw_mask = np.asarray([[True, True, True, True], [True, True, False, True], [True, True, True, True]])
        q2k = types.SimpleNamespace(gather_idxs=raw_idxs, gather_mask=raw_mask)
        compacted = af3_tpu_pallas._compact_q2k(q2k, S=2)
        self.assertEqual(compacted.gather_idxs.tolist(), [[0, 63, 63, -1], [10, 63, 63, 31]])
        self.assertEqual(
            [[bool(v) for v in row] for row in compacted.gather_mask.tolist()],
            [[True, True, False, False], [True, False, False, True]],
        )

    def test_diffusion_head_precomputed_none_falls_back_to_orig(self):
        calls = []
        orig = af3_tpu_pallas._ORIG_DIFF_HEAD_CALL

        def _fake_orig(self_obj, **kwargs):
            calls.append(kwargs)
            return "orig_result"

        af3_tpu_pallas._ORIG_DIFF_HEAD_CALL = _fake_orig
        try:
            out = af3_tpu_pallas._pallas_diffusion_head_call(
                object(),
                positions_noisy="pos",
                noise_level="sig",
                batch="batch",
                embeddings="emb",
                use_conditioning=True,
                precomputed=None,
                only_hoist=False,
            )
            self.assertEqual(out, "orig_result")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["positions_noisy"], "pos")
            self.assertTrue(calls[0]["use_conditioning"])
        finally:
            af3_tpu_pallas._ORIG_DIFF_HEAD_CALL = orig


if __name__ == "__main__":
    unittest.main()

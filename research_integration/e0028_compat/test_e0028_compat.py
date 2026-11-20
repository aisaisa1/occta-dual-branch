"""CPU-only tests for the E0028 compat layer. CUDA is hidden; each test runs in a fresh interpreter.

python -B -m research_integration.e0028_compat.test_e0028_compat
"""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHARED_RUNTIME = REPO / "research_integration/preprocessing_table1/runtime.py"
SHARED_RUNTIME_SHA = "2c0180d69b9c561e10b9088deb7bcd9964e6548f0663804dd3b40dc768aa3900"


def run(code):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(code)], cwd=REPO, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(p.stdout[-3000:] + p.stderr[-3000:])
    return p.stdout


def test_install_uses_archive_and_leaves_shared_file():
    out = run("""
        import inspect, sys, torch
        assert not torch.cuda.is_available()
        from research_integration import e0028_compat as c
        rt = c.install_runtime()
        assert rt.__e0028_compat__ and rt.__file__.endswith('_runtime_compat_20261114.py')
        assert sys.modules['research_integration.preprocessing_table1.runtime'] is rt
        from research_integration.hguc_e0 import update_e0 as e0
        assert e0.load_boundary_state is rt.load_boundary_state
        assert 'expected_checkpoint_sha256' in inspect.signature(rt.load_boundary_state).parameters
        assert rt.REPO_ROOT == c.REPO and c.install_runtime() is rt
        print('ok')
    """)
    assert "ok" in out


def test_refuses_if_shared_runtime_imported_first():
    out = run("""
        import research_integration.preprocessing_table1.runtime
        from research_integration import e0028_compat as c
        try:
            c.install_runtime(); print('NOT REFUSED')
        except RuntimeError as e:
            print('refused', e)
    """)
    assert "refused" in out and "NOT REFUSED" not in out


def test_boundary_gate_on_real_v2_states():
    """Archive load_boundary_state accepts the real P1 v2 boundary files of the VAL predecessors (fake model, CPU)."""
    out = run("""
        import torch, numpy as np
        from research_integration import e0028_compat as c
        rt = c.install_runtime()
        from research_integration.hguc_e0.run_e0 import PROTOCOL_HASH, CACHE, CORRUPTIONS, domain_path
        from research_integration.hguc_e0.update_e0 import CHECKPOINT_HASH
        import json
        initial = json.loads((CACHE / 'places365/INITIAL_STATE.json').read_text(encoding='utf-8'))
        class Opt:
            def load_state_dict(self, s): self.s = s
        class Inner: pass
        class Fake:
            def __init__(self):
                self.model = Inner(); self.model.prompts = torch.zeros(1, 8, 768); self.optimizer = Opt()
            def state_dict(self): return {'model.prompts': self.model.prompts.clone()}
            def load_state_dict(self, sd, strict=True): self.loaded = sd
        for d in ('motion_blur', 'zoom_blur', 'frost'):
            i = CORRUPTIONS.index(d); path = domain_path('places365', i - 1) / 'boundary_state.pt'
            m = Fake()
            try:
                rt.load_boundary_state(path, m, i - 1, PROTOCOL_HASH, expected_checkpoint_sha256=CHECKPOINT_HASH,
                                       expected_initial_state_sha256=initial['initial_state_sha256'])
                reached = 'returned'
            except RuntimeError as e:
                assert 'CUDA RNG' in str(e), e  # final statement (RNG restore); all identity gates passed
                reached = 'all gates passed (stopped at CUDA RNG restore: CUDA hidden)'
            s = torch.load(str(path), map_location='cpu')
            assert s['schema'] == 'doco-table1-boundary-v2'
            assert torch.equal(m.loaded['model.prompts'], s['mutable_model']['model.prompts'])
            assert all(torch.equal(a, b) for a, b in zip(m.adapted_prompt_stats, s['adapted_prompt_stats']))
            assert len(m.ood_scores_pool) == 512 and all(torch.equal(a, b) for a, b in zip(m.train_info, s['train_info']))
            print(d, 'prev', path.parent.name, reached)
            for bad in ('0' * 64,):
                try:
                    rt.load_boundary_state(path, Fake(), i - 1, PROTOCOL_HASH, expected_checkpoint_sha256=bad,
                                           expected_initial_state_sha256=initial['initial_state_sha256'])
                    raise SystemExit('wrong checkpoint hash accepted')
                except RuntimeError as e:
                    assert 'checkpoint identity mismatch' in str(e)
        print('ok')
    """)
    assert out.strip().endswith("ok"), out
    print(out)


def test_prefix_guard():
    out = run("""
        import numpy as np, torch
        import research_integration.e0028_compat.stream_start as ss
        torch.Tensor.cuda = lambda self, *a, **k: self   # CPU stand-in for the fake forward only
        paths = np.array([f'p{i}' for i in range(64 * 40)]); native = np.zeros(64 * 40, bool); native[::3] = True
        logits = np.random.default_rng(0).normal(size=(64 * 40, 4)).astype(np.float32)
        class M:
            gmm_pool_size = 512
            def __init__(self): self.adapted_prompt_stats, self.ood_scores_pool, self.t = None, [], 0
            def __call__(self, x):
                b = self.t; self.t += 1; self.adapted_prompt_stats = [0]; self.ood_scores_pool = [0] * min(512, 64 * self.t)
                return (torch.from_numpy(logits[b*64:(b+1)*64]), 0, 0, 0, torch.from_numpy(native[b*64:(b+1)*64]))
        real = []
        g = ss.PrefixGuard(lambda *a: real.append(a) or {'real': True}, paths, native, 20, lambda e: None)
        m = M()
        batch = lambda b: (torch.zeros(64, 1), None, list(paths[b*64:(b+1)*64]))
        for b in range(20):
            r = g(m, 'NONE', batch(b), native[b*64:(b+1)*64], logits[b*64:(b+1)*64])
            assert r == {'logits_bitwise_p1': True, 'own_mask_equal_native': True, 'detail': {}}, r
        assert not real
        assert g(m, 'NONE', batch(20), native[20*64:21*64], logits[20*64:21*64]) == {'real': True} and len(real) == 1
        # refusals and mismatch detection on a fresh guard
        for case in ('arm', 'mask', 'paths'):
            g2 = ss.PrefixGuard(lambda *a: None, paths, native, 20, lambda e: None)
            arm = 'ORACLE' if case == 'arm' else 'NONE'
            mask = ~native[:64] if case == 'mask' else native[:64]
            bt = batch(20) if case == 'paths' else batch(0)
            try:
                g2(M(), arm, bt, mask, logits[:64]); raise SystemExit(case + ' not refused')
            except RuntimeError:
                pass
        g3 = ss.PrefixGuard(lambda *a: None, paths, native, 20, lambda e: None)
        r3 = g3(M(), 'NONE', batch(0), native[:64], logits[:64] + 1e-7); assert r3['logits_bitwise_p1'] is False and r3['detail']['n_diff_elements'] > 0 and r3['detail']['first_diff_index'] is not None, r3
        print('ok')
    """)
    assert "ok" in out


def test_gaussian_cache_layout():
    out = run("""
        import numpy as np, os
        from research_integration.hguc_e0.run_e0 import CORRUPTIONS, domain_path
        i = CORRUPTIONS.index('gaussian_noise'); assert i == 0
        z = np.load(domain_path('places365', 0) / 'samples.npz')
        m, p = z['native_routing_mask'].astype(bool), z['paths']
        k = [int(m[b*64:(b+1)*64].sum()) for b in range(56)]
        assert k[0] > 1, 'batch 0 must bootstrap (min_samples_for_adapt = 1)'
        assert all(x > 1 for x in k[1:40]), 'every later prefix/window batch must refine'
        win = {os.path.basename(x) for x in p[20*64:40*64]}; probe = {os.path.basename(x) for x in p[40*64:56*64]}
        assert not win & probe and len(probe) == 1024
        assert not (domain_path('places365', -1) / 'boundary_state.pt').exists()
        print('K prefix', k[:20]); print('K window', k[20:40]); print('ok')
    """)
    assert out.strip().endswith("ok"), out
    print(out)


def test_entrypoint_imports_and_frozen_hashes():
    out = run("""
        from research_integration.e0028_compat import run_e0028 as r
        r.verify_frozen()
        import research_integration.utility_hierarchical_routing.p3b_core.run_p3b as p
        assert p.LAYOUT['gaussian_noise'] == 20 and p.EVAL_AFTER == (10, 20) and p.WINDOW == 20 and p.PROBE_BATCHES == 16
        assert p.step.__module__ == 'research_integration.oracle_ub.run_ub'   # untouched until install_stream_start
        print('ok')
    """)
    assert "ok" in out


def test_f0011_restore_device_and_aliasing():
    """Real v2 boundary files; the fake prompt lives on 'meta' so the prompt device differs from CPU (as CUDA does on GPU).
    Repaired runtime -> saved statistics on CPU, storage disjoint. Verbatim archive -> statistics follow the prompt device
    (the F0011 bug) and the aliasing assertion rejects it. A CPU prompt (same device) is detected as aliasing."""
    out = run("""
        import importlib.util, json, sys, torch
        from research_integration import e0028_compat as c
        rt = c.install_runtime()
        from research_integration.e0028_compat.integrity import assert_no_prompt_aliasing
        from research_integration.hguc_e0.run_e0 import PROTOCOL_HASH, CACHE, CORRUPTIONS, domain_path
        from research_integration.hguc_e0.update_e0 import CHECKPOINT_HASH
        spec = importlib.util.spec_from_file_location('research_integration.preprocessing_table1._archive_verbatim', c.HERE / '_runtime_archive_20261106.py')
        arc = importlib.util.module_from_spec(spec); spec.loader.exec_module(arc)
        initial = json.loads((CACHE / 'places365/INITIAL_STATE.json').read_text(encoding='utf-8'))
        class Opt:
            def load_state_dict(self, s): pass
        class Inner: pass
        class Fake:
            def __init__(self, dev):
                self.model = Inner(); self.model.prompts = torch.nn.Parameter(torch.zeros(1, 8, 768, device=dev)); self.optimizer = Opt()
            def state_dict(self): return {'model.prompts': torch.zeros(1, 8, 768)}  # content irrelevant; device comes from model.model.prompts
            def load_state_dict(self, sd, strict=True): pass
            def _get_saved_prompt_tensor(self):  # DOCO.method verbatim
                p = self.model.prompts; return self.adapted_prompt_stats[2].to(device=p.device, dtype=p.dtype)
        def load(mod, dev, d):
            i = CORRUPTIONS.index(d); m = Fake(dev)
            try:
                mod.load_boundary_state(domain_path('places365', i - 1) / 'boundary_state.pt', m, i - 1, PROTOCOL_HASH,
                    expected_checkpoint_sha256=CHECKPOINT_HASH, expected_initial_state_sha256=initial['initial_state_sha256'])
            except RuntimeError as e:
                assert 'CUDA RNG' in str(e), e
            return m
        for d in ('motion_blur', 'zoom_blur', 'frost'):
            m = load(rt, 'meta', d)
            assert [s.device.type for s in m.adapted_prompt_stats] == ['cpu'] * 3
            print(d, 'repaired:', assert_no_prompt_aliasing(m))
            a = load(arc, 'meta', d)
            assert [s.device.type for s in a.adapted_prompt_stats] == ['meta'] * 3
            try:
                assert_no_prompt_aliasing(a); raise SystemExit('archive bug not detected')
            except RuntimeError as e:
                print(d, 'verbatim archive rejected:', e)
        m = load(rt, 'cpu', 'motion_blur')   # same-device prompt: .to() returns the same tensor
        assert m._get_saved_prompt_tensor() is m.adapted_prompt_stats[2]
        try:
            assert_no_prompt_aliasing(m); raise SystemExit('same-device aliasing not detected')
        except RuntimeError as e:
            print('same-device aliasing rejected:', e)
        print('ok')
    """)
    assert out.strip().endswith("ok"), out
    print(out)


def test_saved_prompt_watch_with_doco_ema():
    """DOCO's own _update_prompt_stats after an AdamW step: separate copy -> PASS; aliased copy (F0011) -> detected."""
    out = run("""
        import sys, torch, types
        sys.path.insert(0, 'imagenet')
        from method.doco import DOCO
        from research_integration.e0028_compat.integrity import SavedPromptWatch
        def scenario(alias):
            torch.manual_seed(0)
            saved = [torch.randn(768), torch.rand(768) + .5, torch.randn(1, 8, 768)]
            m = types.SimpleNamespace(ema_alpha=0.999, adapted_prompt_stats=[s.clone() for s in saved], model=types.SimpleNamespace())
            src = m.adapted_prompt_stats[2]
            m.model.prompts = torch.nn.Parameter(src if alias else src.clone())  # alias: same storage, as .to(same device)
            w = SavedPromptWatch(m)
            opt = torch.optim.AdamW([m.model.prompts], lr=.1); (m.model.prompts ** 2).sum().backward(); opt.step()
            DOCO._update_prompt_stats(m, torch.randn(768), torch.rand(768))
            return w.check()
        ok, bad = scenario(False), scenario(True)
        print('separate copy:', ok); print('aliased copy :', bad)
        assert all(ok.values()) and not bad['pre_step_saved_object_unchanged'] and not bad['saved_equals_doco_ema']
        print('ok')
    """)
    assert out.strip().endswith("ok"), out
    print(out)


def test_f0010_p1_image_root_integrity():
    out = run("""
        import json, numpy as np
        from research_integration import e0028_compat as c
        rt = c.install_runtime()
        from research_integration.hguc_e0 import update_e0 as e0
        from research_integration.hguc_e0.run_e0 import CORRUPTIONS, domain_path
        from research_integration.e0028_compat.integrity import use_p1_image_root
        for d in ('gaussian_noise', 'motion_blur', 'zoom_blur', 'frost'):
            dd = domain_path('places365', CORRUPTIONS.index(d))
            paths = np.load(dd / 'samples.npz')['paths']
            rec = json.loads((dd / 'metrics.json').read_text(encoding='utf-8'))['sample_id_sha256']
            print(d, use_p1_image_root(e0, paths, rec, rt.paths_hash))
            try:
                use_p1_image_root(e0, paths, '0' * 64, rt.paths_hash); raise SystemExit('wrong sample hash accepted')
            except RuntimeError:
                pass
        g = [str(p) for p in np.load(domain_path('places365', 0) / 'samples.npz')['paths']]
        for name in ('smoke_0046', 'smoke_0024', 'smoke_0027', 'smoke_0033'):
            assert any(name in p for p in g[:56 * 64]), name
        print('ok')
    """)
    assert out.strip().endswith("ok"), out
    print(out)


def test_logit_capture_diagnostic():
    out = run("""
        import numpy as np, torch
        from research_integration.e0028_compat.integrity import LogitCapture
        class M(torch.nn.Module):
            def forward(self, x): return (x * 2, 0, 0, 0, x > 0)
        m = M(); cap = LogitCapture(m)
        x = torch.randn(64, 5); ref = (x * 2).numpy().copy(); m(x)
        assert cap.diff(ref)['n_diff_elements'] == 0 and cap.diff(ref)['max_abs_logit_diff'] == 0.0
        ref[3, 1] += 1e-6
        d = cap.diff(ref); assert d['n_diff_elements'] == 1 and d['first_diff_index'] == [3, 1] and d['max_abs_logit_diff'] > 0
        print(d); print('ok')
    """)
    assert "ok" in out


if __name__ == "__main__":
    before = hashlib.sha256(SHARED_RUNTIME.read_bytes()).hexdigest()
    assert before == SHARED_RUNTIME_SHA, "shared runtime.py changed again"
    results = {}
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); results[name] = "PASS"
            except Exception as e:  # noqa: BLE001
                results[name] = f"FAIL: {str(e)[-1500:]}"
    after = hashlib.sha256(SHARED_RUNTIME.read_bytes()).hexdigest()
    results["shared_runtime_unchanged"] = "PASS" if after == before else "FAIL"
    print(json.dumps(results, indent=1))
    sys.exit(0 if all(v == "PASS" for v in results.values()) else 1)

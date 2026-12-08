"""Non-functional requirement tests. Test IDs match docs/FR_NFR_test_cases.md."""
import os
import statistics
import time


import config as C
import predict as P


# NFR1 Performance: prediction + explanation latency
def test_TC_NFR1_01_latency_under_2s(bundle, typical):
    raw = P.build_record(**typical)
    times = []
    for _ in range(50):
        t = time.perf_counter()
        P.predict(bundle, raw)
        P.explain(bundle, raw)
        times.append(time.perf_counter() - t)
    p95 = sorted(times)[int(0.95 * len(times)) - 1]
    print(f"median {statistics.median(times) * 1000:.1f} ms, p95 {p95 * 1000:.1f} ms")
    assert p95 < 2.0


# NFR2 Performance: cold start, loading saved models
def test_TC_NFR2_01_model_load_under_5s():
    t = time.perf_counter()
    _, source = P.load_models(allow_retrain=False)
    dt = time.perf_counter() - t
    print(f"load {dt * 1000:.0f} ms from {source}")
    assert dt < 5.0


# NFR2b: cold start when saved models are unusable (e.g. new library version on the cloud)
def test_TC_NFR2_02_retrain_fallback_under_60s(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MODEL_DIR", tmp_path)   # no model files there
    t = time.perf_counter()
    b, source = P.load_models()
    dt = time.perf_counter() - t
    print(f"retrain {dt:.1f} s")
    assert source.startswith("retrained") and dt < 60
    lr = b["holdout"]["Logistic Regression"]
    assert (lr["TN"], lr["FP"], lr["FN"], lr["TP"]) == (11413, 6283, 934, 1370)


# NFR3 Accuracy: screening recall and discrimination on unseen data
def test_TC_NFR3_01_holdout_recall_and_auc(bundle):
    lr = bundle["holdout"]["Logistic Regression"]
    assert lr["recall"] >= 0.55 and lr["roc_auc"] >= 0.65


# NFR4 Reliability: invalid input never crashes the app
def test_TC_NFR4_01_app_shows_error_not_crash():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(C.ROOT / "app" / "app.py"), default_timeout=120).run()
    # weight 150 kg at height 150 cm -> BMI 66.7, outside the trained range
    nums = {n.label: n for n in at.number_input}
    nums["Height (cm)"].set_value(150.0)
    nums["Weight (kg)"].set_value(150.0)
    at.button[0].click().run()
    assert not at.exception
    assert any("BMI" in e.value for e in at.error)


# NFR5 Reproducibility: same seed -> identical data and identical model output
def test_TC_NFR5_01_deterministic(typical):
    from generate_data import generate
    a, b = generate(n=5000), generate(n=5000)
    assert a.equals(b)
    b1, _ = P.load_models()
    raw = P.build_record(**typical)
    assert P.predict(b1, raw)["risk"] == P.predict(P.load_models()[0], raw)["risk"]


# NFR6 Resource utilisation: memory
def test_TC_NFR6_01_peak_memory_under_1GB(bundle, typical):
    import psutil
    raw = P.build_record(**typical)
    for _ in range(20):
        P.predict(bundle, raw)
        P.explain(bundle, raw)
    rss = psutil.Process(os.getpid()).memory_info().rss / 2 ** 20
    print(f"RSS {rss:.0f} MB")
    assert rss < 1024


# NFR7 Privacy: a prediction writes nothing to disk
def test_TC_NFR7_01_no_user_data_written(bundle, typical):
    def snapshot():
        return {p: p.stat().st_mtime for p in C.ROOT.rglob("*") if p.is_file() and "__pycache__" not in str(p)
                and ".pytest_cache" not in str(p)}
    before = snapshot()
    P.predict(bundle, P.build_record(**typical))
    P.explain(bundle, P.build_record(**typical))
    assert snapshot() == before


# NFR8 Maintainability: every module documented
def test_TC_NFR8_01_modules_have_docstrings():
    import ast
    for f in list((C.ROOT / "src").glob("*.py")) + [C.ROOT / "app" / "app.py"]:
        assert ast.get_docstring(ast.parse(f.read_text(encoding="utf-8"))), f.name

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from nanoforge.config import ModelConfig
from nanoforge.model.transformer import NanoForgeLM
from nanoforge.serve import app as serve_app_mod
from nanoforge.serve.app import create_app
from nanoforge.serve.engine import InferenceEngine, ServeSettings, validate_python_ast


def _write_dummy_checkpoint(path: Path, *, with_orig_mod: bool = False) -> Path:
    torch.manual_seed(123)
    cfg = ModelConfig(
        vocab_size=16384,
        max_seq_len=128,
        n_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        pos_encoding="rope",
        mlp_type="swiglu",
        tie_weights=True,
    )
    model = NanoForgeLM(cfg)
    state = model.state_dict()
    if with_orig_mod:
        state = {f"_orig_mod.{k}": v for k, v in state.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": asdict(cfg),
            "model_state_dict": state,
            "optimizer_state_dict": {"dummy": torch.tensor([1.0])},
            "step": 10,
        },
        path,
    )
    return path


def _parse_sse_events(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest.fixture(scope="module")
def dummy_ckpt(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_dummy_checkpoint(tmp_path_factory.mktemp("ckpt") / "dummy_infer.pt")


def test_validate_python_ast_cases() -> None:
    ok, err = validate_python_ast("```python\ndef add(a, b):\n    return a + b\n```")
    assert ok is True and err is None

    ok, err = validate_python_ast("```python\ndef broken(:\n    pass\n```")
    assert ok is False and err is not None and "SyntaxError" in err

    ok, err = validate_python_ast("def mul(a, b):\n    return a * b")
    assert ok is True and err is None

    ok, err = validate_python_ast("    return a + b", prompt="def add(a, b):\n", mode="raw")
    assert ok is True and err is None

    ok, err = validate_python_ast("    return (", prompt="def add(a, b):\n", mode="raw")
    assert ok is False and err is not None and "SyntaxError" in err

    ok, err = validate_python_ast("   ")
    assert ok is False and err == "Empty output"

    ok, err = validate_python_ast("Here is a plain English explanation without code.")
    assert ok is None and err is None


def test_health_info_and_generate_endpoints(dummy_ckpt: Path) -> None:
    settings = ServeSettings(
        checkpoint_path=str(dummy_ckpt),
        tokenizer_dir="artifacts/tokenizer",
        dtype="float32",
        device="cpu",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["model_loaded"] is True
        assert hdata["dtype"] == "float32"
        assert hdata["device"] == "cpu"
        assert hdata["rss_mb"] > 0
        assert hdata["error"] is None

        info = client.get("/api/info")
        assert info.status_code == 200
        idata = info.json()
        assert idata["model_loaded"] is True
        assert idata["specs"]["n_layers"] == 2
        assert idata["specs"]["gqa_ratio"] == "2:1"
        assert idata["benchmarks"]["sft_python"]["ast_valid_pct"] == 94.0

        for mode, prompt in [
            ("sft", "Write a function add(a, b) returning a + b."),
            ("raw", "def add(a, b):\n"),
        ]:
            resp = client.post(
                "/api/generate",
                json={
                    "prompt": prompt,
                    "mode": mode,
                    "max_new_tokens": 12,
                    "temperature": 0.0,
                    "top_k": 0,
                },
            )
            assert resp.status_code == 200
            gdata = resp.json()
            assert set(gdata.keys()) >= {
                "generated_text",
                "full_text",
                "tokens_generated",
                "prompt_tokens",
                "elapsed_ms",
                "ttft_ms",
                "tok_per_sec",
                "stop_reason",
                "ast_valid",
                "ast_error",
            }
            assert 0 <= gdata["tokens_generated"] <= 12
            assert gdata["elapsed_ms"] > 0
            assert gdata["prompt_tokens"] > 0


def test_generate_validation_and_stream_sse(dummy_ckpt: Path) -> None:
    settings = ServeSettings(
        checkpoint_path=str(dummy_ckpt),
        tokenizer_dir="artifacts/tokenizer",
        dtype="float32",
        device="cpu",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        bad_blank = client.post("/api/generate", json={"prompt": "   "})
        assert bad_blank.status_code == 422

        bad_temp = client.post("/api/generate", json={"prompt": "hi", "temperature": 5.0})
        assert bad_temp.status_code == 422

        with client.stream(
            "POST",
            "/api/generate/stream",
            json={
                "prompt": "def square(x):",
                "mode": "raw",
                "max_new_tokens": 10,
                "temperature": 0.7,
                "top_k": 20,
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            assert stream_resp.headers["content-type"].startswith("text/event-stream")
            body = stream_resp.read().decode("utf-8")

        events = _parse_sse_events(body)
        assert events[0][0] == "start"
        assert events[-1][0] == "done"
        token_text = "".join(payload["token"] for name, payload in events if name == "token")
        done_payload = events[-1][1]
        assert token_text == done_payload["generated_text"]
        assert "ast_valid" in done_payload
        assert "tok_per_sec" in done_payload


def test_missing_checkpoint_returns_degraded_503(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pt"
    settings = ServeSettings(checkpoint_path=str(missing), tokenizer_dir="artifacts/tokenizer")
    app = create_app(settings=settings)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "error"
        assert hdata["model_loaded"] is False
        assert hdata["error"] is not None

        gen = client.post("/api/generate", json={"prompt": "Write fib(n)"})
        assert gen.status_code == 503

        stream = client.post("/api/generate/stream", json={"prompt": "Write fib(n)"})
        assert stream.status_code == 503


def test_auto_download_from_weights_url_and_dtypes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    served_dir = tmp_path / "remote"
    _write_dummy_checkpoint(served_dir / "model.pt", with_orig_mod=True)

    handler = partial(SimpleHTTPRequestHandler, directory=str(served_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        dest = tmp_path / "downloaded" / "sft_python_infer.pt"
        settings = ServeSettings(
            checkpoint_path=str(dest),
            weights_url=f"http://127.0.0.1:{port}/model.pt",
            tokenizer_dir="artifacts/tokenizer",
            dtype="int8",
            device="cpu",
        )
        engine = InferenceEngine(settings)
        engine.load()
        assert engine.is_loaded
        assert dest.exists()
        assert engine.active_dtype == "int8"

        app = create_app(engine=engine, settings=settings)
        with TestClient(app) as client:
            resp = client.post(
                "/api/generate",
                json={"prompt": "Return 42", "mode": "sft", "max_new_tokens": 6, "temperature": 0.0},
            )
            assert resp.status_code == 200
            assert resp.json()["tokens_generated"] <= 6
    finally:
        server.shutdown()
        server.server_close()


def test_bfloat16_loading_and_generation(dummy_ckpt: Path) -> None:
    settings = ServeSettings(
        checkpoint_path=str(dummy_ckpt),
        tokenizer_dir="artifacts/tokenizer",
        dtype="bfloat16",
        device="cpu",
    )
    engine = InferenceEngine(settings)
    engine.load()
    assert engine.is_loaded
    assert engine.active_dtype == "bfloat16"
    resp = engine.generate(
        serve_app_mod.GenerateRequest(
            prompt="def hello():",
            mode="raw",
            max_new_tokens=5,
            temperature=0.0,
        )
    )
    assert resp.tokens_generated <= 5


def test_prequantized_int8_checkpoint_loading(tmp_path: Path) -> None:
    cfg = ModelConfig(
        vocab_size=16384,
        max_seq_len=128,
        n_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
    )
    model = NanoForgeLM(cfg).eval()
    qmodel = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    int8_path = tmp_path / "dummy_int8.pt"
    torch.save(
        {
            "format": "nanoforge-infer-v1",
            "dtype": "int8",
            "quantization": "dynamic_int8",
            "model_config": asdict(cfg),
            "model_state_dict": qmodel.state_dict(),
        },
        int8_path,
    )

    engine = InferenceEngine(
        ServeSettings(
            checkpoint_path=str(int8_path),
            tokenizer_dir="artifacts/tokenizer",
            dtype="auto",
            device="cpu",
        )
    )
    engine.load()
    assert engine.is_loaded
    assert engine.active_dtype == "int8"
    resp = engine.generate(
        serve_app_mod.GenerateRequest(
            prompt="Write add(a, b)",
            mode="sft",
            max_new_tokens=4,
            temperature=0.0,
        )
    )
    assert resp.tokens_generated <= 4


def test_static_and_index_serving(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_ckpt: Path) -> None:
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>nano-forge landing</body></html>", encoding="utf-8")
    (static_dir / "playground.html").write_text("<html><body>nano-forge playground</body></html>", encoding="utf-8")
    (static_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    monkeypatch.setattr(serve_app_mod, "STATIC_DIR", static_dir)
    app = create_app(
        settings=ServeSettings(
            checkpoint_path=str(dummy_ckpt),
            tokenizer_dir="artifacts/tokenizer",
            preload=False,
        )
    )
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "nano-forge landing" in root.text

        playground = client.get("/playground")
        assert playground.status_code == 200
        assert "nano-forge playground" in playground.text

        js = client.get("/static/app.js")
        assert js.status_code == 200
        assert "console.log('ok')" in js.text


def test_real_static_assets_present(dummy_ckpt: Path) -> None:
    app = create_app(
        settings=ServeSettings(
            checkpoint_path=str(dummy_ckpt),
            tokenizer_dir="artifacts/tokenizer",
            preload=False,
        )
    )
    with TestClient(app) as client:
        for path in ("/", "/playground", "/static/styles.css", "/static/landing.js", "/static/app.js"):
            resp = client.get(path)
            assert resp.status_code == 200

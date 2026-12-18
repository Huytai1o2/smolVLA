"""Serve the evaluated full-TRAIN hybrid through the local demo and API."""

from __future__ import annotations

import argparse
from contextvars import ContextVar
import hashlib
from http.server import ThreadingHTTPServer
from importlib.resources import files
import json
import logging
from pathlib import Path
import sys
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

from .coreiot import CoreIoTPublisher
from .dataset import require
from .demo_server import decode_image, handler_for
from .deploy_log import configure, log
from .preflight import project_root

ROOT = project_root()
RUN = ROOT / "outputs/research/accuracy70/full-train-hybrid-refit-v1"
BUNDLE = RUN / "best"
CANDIDATE_ID = "agrivla-wording-v1-full-train-refit-research-v1"
API_VERSION = "agrivla.hybrid.v1"
ENCODER_REPORT = ROOT / "reports/accuracy70/step07-20261123-frozen-hybrid-v1"
MANIFEST_SHA = "6c77e8a5853523d0cb04a5356aa7cf9a88e6b5972c1000ce4b215da5df3bc9c2"
RESULT_SHA = "88245dcf696404bad53abbbed43c271db54722d155bdbee8d406981c16da1404"
TRACE = ContextVar("inference_trace", default=None)
STAGE_TIMES = ContextVar("stage_times", default=None)


def verify_sha(path: Path, expected: str):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == expected, f"Sai SHA256 của {path}")


def load_full_train():
    manifest_path = BUNDLE / "manifest.json"
    verify_sha(manifest_path, MANIFEST_SHA)
    manifest = json.loads(manifest_path.read_text())
    require(manifest["candidate_id"] == CANDIDATE_ID, "Sai model ID")
    require(set(manifest["weights"]) == {"image.npz", "text.npz"}, "Bundle thiếu trọng số")
    for name, digest in manifest["weights"].items():
        verify_sha(BUNDLE / name, digest)
    verify_sha(ENCODER_REPORT / "hybrid-bundle/manifest.json", manifest["encoder_source"])

    result_path = RUN / "result.json"
    verify_sha(result_path, RESULT_SHA)
    result = json.loads(result_path.read_text())
    require(result["best"] == "best", "Kết quả đánh giá không chỉ đến bundle này")

    # Reuse the encoder, preprocessing, policy and head decoder used in VALID720.
    sys.path.insert(0, str(ENCODER_REPORT))
    from hybrid import Hybrid, read_arrays

    model = Hybrid(1)
    model.vision_weights = read_arrays(BUNDLE / "image.npz", 5)
    model.text_weights = read_arrays(BUNDLE / "text.npz", 14)
    model.manifest = {**model.manifest, "candidate_id": CANDIDATE_ID}
    return model, result["scores"]["refit"]


def time_pool(encoder, name):
    pool = encoder.pool

    def measured(value):
        start = time.perf_counter()
        try:
            return pool(value)
        finally:
            times = STAGE_TIMES.get()
            if times is not None:
                times[name] = round((time.perf_counter() - start) * 1000, 1)

    encoder.pool = measured


def image_kib(value):
    if not isinstance(value, str) or (comma := value.find(",")) < 0:
        return None
    padding = 2 if value.endswith("==") else int(value.endswith("="))
    return round(max(0, (len(value) - comma - 1) * 3 // 4 - padding) / 1024, 1)


def predict_empty_instruction(model, images):
    """Use the loaded Hybrid pipeline after its nonempty-text input check."""
    from hybrid import compose

    require(isinstance(images, list) and len(images) == 3, "Cần đúng ba ảnh theo thứ tự vùng 1, 2, 3")
    arrays = [decode_image(image) for image in images]
    text_features = model.text.pool([""])[0]
    request_id = model._predict(model._standardize(text_features, model.text_weights), model.text_weights)[0]
    image_features = model.vision.pool(arrays)
    wilt = model._predict(model._standardize(image_features, model.vision_weights), model.vision_weights)
    return compose(model.manifest, model.fold, wilt, model.manifest["labels"][request_id])


def start_publisher():
    try:
        publisher = CoreIoTPublisher.from_environment(ROOT)
        if publisher:
            publisher.start()
        return publisher
    except Exception as error:
        log("MQTT", "setup_failed", level=logging.WARNING, error=type(error).__name__,
            dependency="paho-mqtt==2.1.0")
        return None


class HybridRuntime:
    def __init__(self, publisher=None):
        self.status = "loading"
        self.error = None
        self.model = None
        self.validation = None
        self.lock = threading.Lock()
        self.publisher = publisher

    def load(self):
        start = time.perf_counter()
        log("MODEL", "loading", id=CANDIDATE_ID, device="cpu", bundle=str(BUNDLE))
        try:
            self.model, self.validation = load_full_train()
            time_pool(self.model.text, "text_encoder_ms")
            time_pool(self.model.vision, "vision_encoder_ms")
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            self.status = "error"
            log("MODEL", "load_error", level=logging.ERROR, error=self.error)
            return
        self.status = "ready"
        stats = self.validation
        log("MODEL", "ready", load_ms=round((time.perf_counter() - start) * 1000, 1),
            image_head="960→5", text_head="960→14", tokenizer_limit=96, rgb="3×256×256",
            zone_valid=f"{stats['zone_correct']}/{stats['n'] * 3}", exact_valid=f"{stats['exact_correct']}/{stats['n']}")

    def status_payload(self):
        return {
            "status": self.status,
            "error": self.error,
            "device": "cpu",
            "api_version": API_VERSION,
            "candidate_id": CANDIDATE_ID,
            "checkpoint": str(BUNDLE),
            "validation": self.validation,
            "mqtt": self.publisher.status_payload() if self.publisher else {"status": "disabled"},
        }

    def predict(self, payload, *, allow_empty_instruction=False):
        require(self.status == "ready", "Model chưa sẵn sàng. Hãy đợi trạng thái READY.")
        inference_id = TRACE.get() or uuid4().hex
        prompt = payload.get("instruction") if isinstance(payload, dict) else None
        preview = prompt if isinstance(prompt, str) else ""
        if self.publisher:
            preview = preview.replace(self.publisher.token, "[REDACTED]")
        images = payload.get("images") if isinstance(payload, dict) else None
        log("INPUT", "received", trace=inference_id, instruction=preview[:120],
            truncated=len(preview) > 120, images=len(images) if isinstance(images, list) else None,
            image_kib=[image_kib(value) for value in images] if isinstance(images, list) and len(images) == 3 else None)
        queued_at = time.perf_counter()
        with self.lock:
            started = time.perf_counter()
            stages = {}
            marker = STAGE_TIMES.set(stages)
            try:
                if allow_empty_instruction and prompt == "":
                    prediction = predict_empty_instruction(self.model, images)
                else:
                    prediction = self.model.predict(payload)
            except Exception as error:
                log("MODEL", "infer_error", level=logging.WARNING, trace=inference_id,
                    error=type(error).__name__)
                raise
            finally:
                STAGE_TIMES.reset(marker)
            log("MODEL", "inferred", trace=inference_id, intent=prediction["intent"],
                params=prediction["intent_params"], wilt=prediction["predicted_wilt"], **stages,
                wait_ms=round((started - queued_at) * 1000, 1),
                total_ms=round((time.perf_counter() - started) * 1000, 1))
            action = prediction["quantized_action"]
            log("ACTION", "predicted", trace=inference_id, vector=action)
            if self.publisher:
                try:
                    self.publisher.submit(inference_id, action)
                except Exception as error:
                    log("MQTT", "submit_error", level=logging.WARNING, trace=inference_id,
                        error=type(error).__name__)
            return prediction


def serve(port: int):
    runtime = HybridRuntime()

    class HybridHandler(handler_for(runtime)):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                return self.send_bytes(200, assets.joinpath("hybrid.html").read_bytes(),
                                       "text/html; charset=utf-8")
            if path == "/hybrid.js":
                return self.send_bytes(200, assets.joinpath("hybrid.js").read_bytes(),
                                       "text/javascript; charset=utf-8")
            return super().do_GET()

        def do_POST(self):
            marker = TRACE.set(uuid4().hex)
            try:
                return super().do_POST()
            finally:
                TRACE.reset(marker)

        def end_headers(self):
            if trace := TRACE.get():
                self.send_header("X-Request-ID", trace)
            super().end_headers()

        def log_request(self, code="-", size="-"):
            if self.command != "POST" and (not isinstance(code, int) or code < 400):
                return
            path = getattr(self, "path", "").partition("?")[0]
            log("HTTP", "response", method=self.command,
                route=path if path in ("/", "/api/infer", "/api/status", "/api/examples") else "/other",
                status=code, trace=TRACE.get(),
                level=logging.WARNING if isinstance(code, int) and code >= 400 else logging.INFO)

        def log_message(self, _format, *_args):
            log("HTTP", "protocol_error", level=logging.WARNING, trace=TRACE.get())

    assets = files("agri_vla").joinpath("web")
    with ThreadingHTTPServer(("127.0.0.1", port), HybridHandler) as server:
        log("WEB", "listening", address=f"http://127.0.0.1:{port}", infer="/api/infer")
        runtime.publisher = start_publisher()
        threading.Thread(target=runtime.load, daemon=True, name="agrivla-hybrid-loader").start()
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            if runtime.publisher:
                runtime.publisher.close()
            log("WEB", "stopped", port=port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Cổng phải trong khoảng 1024–65535.")
    configure()
    serve(args.port)


if __name__ == "__main__":
    main()

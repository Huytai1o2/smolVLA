"""Serve live camera frames and run irrigation inference every ten seconds."""

import argparse
from base64 import b64encode
from http.server import ThreadingHTTPServer
from importlib.resources import files
from io import BytesIO
import json
import logging
from threading import Event, Lock, Thread
import time
from urllib.parse import urlsplit

from gateway.gateway_receive import BIND_ADDRESS, CAMERA_PATHS, PORT, Receiver, send_frame
from PIL import Image

from speech.speech_transcribe import Transcriber, handle_transcribe

from .dataset import require
from .demo_server import handler_for
from .deploy_log import configure, log
from .hybrid_deploy import HybridRuntime, start_publisher

INFERENCE_INTERVAL = 10
MAX_INSTRUCTION_BYTES = 16 * 1024


class LiveInference:
    def __init__(self, receiver: Receiver, runtime, *, require_instruction=False):
        self.receiver = receiver
        self.runtime = runtime
        self.require_instruction = require_instruction
        with BytesIO() as buffer:
            Image.new("RGB", (256, 256), (0, 0, 0)).save(buffer, format="PNG")
            self.black_image = "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")
        self.lock = Lock()
        self.instruction = ""
        self.instruction_once = False
        self.instruction_version = 0
        self.running_instruction = None
        self.running = False
        self.error = None
        self.result = None

    def set_instruction(self, instruction, *, once=False):
        require(isinstance(instruction, str) and len(instruction) <= 1000,
                "Câu lệnh phải là văn bản tối đa 1.000 ký tự.")
        require(type(once) is bool, "Trường once phải là true hoặc false.")
        instruction.encode("utf-8")  # Validate text before storing it in a UTF-8 response.
        with self.lock:
            self.instruction = instruction if instruction.strip() else ""
            self.instruction_once = once
            self.instruction_version += 1

    def status_payload(self):
        frames = self.receiver.get_frames()
        with self.lock:
            payload = {
                "model": self.runtime.status_payload(),
                "interval_seconds": INFERENCE_INTERVAL,
                "frames": [str(frame.captured_at_us) if frame is not None else None for frame in frames],
                "instruction": self.instruction,
                "running_instruction": self.running_instruction,
                "running": self.running,
                "error": self.error,
                "result": self.result,
            }
            if self.require_instruction:
                payload["waiting_for_instruction"] = not self.instruction
            return payload

    def infer_once(self):
        frames = self.receiver.get_frames()
        with self.lock:
            if self.require_instruction and not self.instruction:
                return
            instruction = self.instruction
            version = self.instruction_version
            self.running_instruction = instruction
            self.running = True
            self.error = None
        started = time.monotonic()
        result = None
        error_message = None
        try:
            images = [
                self.black_image if frame is None else "data:image/jpeg;base64," + b64encode(frame.jpeg).decode("ascii")
                for frame in frames
            ]
            payload = {"instruction": instruction, "images": images}
            if self.require_instruction:
                prediction = self.runtime.predict(payload)
            else:
                prediction = self.runtime.predict(payload, allow_empty_instruction=True)
        except Exception as error:
            log("LIVE", "cycle_error", level=logging.WARNING, error=type(error).__name__)
            error_message = str(error) or type(error).__name__
        else:
            result = {
                "prediction": prediction,
                "instruction": instruction,
                "captured_at_us": [str(frame.captured_at_us) if frame is not None else None for frame in frames],
                "completed_at_ms": time.time_ns() // 1_000_000,
                "elapsed_ms": round(1000 * (time.monotonic() - started)),
            }

        with self.lock:
            # A newer submission, even of identical text, belongs to the next cycle.
            if self.instruction_once and self.instruction_version == version:
                self.instruction = ""
                self.instruction_once = False
            if result is not None:
                self.result = result
            self.error = error_message
            self.running_instruction = None
            self.running = False

    def run(self, stopped: Event):
        self.runtime.load()
        if self.runtime.status != "ready":
            return
        next_tick = time.monotonic()
        while not stopped.is_set():
            self.infer_once()
            next_tick += INFERENCE_INTERVAL
            now = time.monotonic()
            if next_tick < now:
                next_tick += (1 + (now - next_tick) // INFERENCE_INTERVAL) * INFERENCE_INTERVAL
            stopped.wait(max(0, next_tick - time.monotonic()))


def live_handler(live: LiveInference, transcriber=None):
    assets = files("agri_vla").joinpath("web")
    routes = {
        "/": ("hybrid_live.html", "text/html; charset=utf-8"),
        "/demo.css": ("demo.css", "text/css; charset=utf-8"),
        "/hybrid_live.js": ("hybrid_live.js", "text/javascript; charset=utf-8"),
    }

    class Handler(handler_for(live.runtime)):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/live":
                return self.send_json(200, live.status_payload())
            if path == "/api/status":
                return self.send_json(200, live.runtime.status_payload())
            if path in CAMERA_PATHS:
                return send_frame(self, live.receiver.get_frame(CAMERA_PATHS[path]))
            if path == "/api/speech":
                return self.send_json(200, {"available": bool(transcriber and transcriber.available)})
            if path in routes:
                name, content_type = routes[path]
                return self.send_bytes(200, assets.joinpath(name).read_bytes(), content_type)
            return self.send_json(404, {"error": "Not found"})

        def do_POST(self):
            path = urlsplit(self.path).path
            if path == "/api/transcribe":
                return handle_transcribe(self, transcriber)
            if path != "/api/instruction":
                return self.send_json(404, {"error": "Not found"})
            try:
                require(self.headers.get_content_type() == "application/json",
                        "Content-Type phải là application/json.")
                length = int(self.headers.get("Content-Length", "0"))
                require(0 < length <= MAX_INSTRUCTION_BYTES, "Kích thước request không hợp lệ.")
                self.connection.settimeout(5)
                payload = json.loads(self.rfile.read(length))
                require(isinstance(payload, dict) and "instruction" in payload
                        and set(payload) <= {"instruction", "once"},
                        "Request cần trường instruction và có thể kèm once.")
                live.set_instruction(payload["instruction"], once=payload.get("once", False))
            except TimeoutError:
                return self.send_json(408, {"error": "Hết thời gian đọc câu lệnh."})
            except ValueError as error:
                return self.send_json(400, {"error": str(error)})
            return self.send_json(200, {"saved": True})

        def log_message(self, message, *args):
            logging.getLogger(__name__).debug(message, *args)

    return Handler


def serve(web_port: int, gateway_bind: str, gateway_port: int, runtime, *, require_instruction=False):
    stopped = Event()
    with Receiver((gateway_bind, gateway_port), None) as receiver:
        live = LiveInference(receiver, runtime, require_instruction=require_instruction)
        with ThreadingHTTPServer(("127.0.0.1", web_port), live_handler(live, Transcriber())) as web:
            log("CAMERA", "listening", address=f"http://{gateway_bind}:{receiver.server_port}",
                paths=list(CAMERA_PATHS))
            log("WEB", "listening", address=f"http://127.0.0.1:{web.server_port}",
                interval_seconds=INFERENCE_INTERVAL)
            runtime.publisher = start_publisher()
            camera_thread = Thread(target=receiver.serve_forever, name="camera-receiver")
            worker = Thread(target=live.run, args=(stopped,), name="live-inference")
            camera_thread.start()
            try:
                worker.start()
                web.serve_forever(poll_interval=0.2)
            except KeyboardInterrupt:
                pass
            finally:
                stopped.set()
                receiver.shutdown()
                camera_thread.join()
                if worker.is_alive():
                    worker.join()
                if runtime.publisher:
                    runtime.publisher.close()
                log("WEB", "stopped", port=web.server_port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("hybrid", "smolvla-9000"), default="hybrid",
                        help="Model cho web camera trực tiếp")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda",
                        help="Thiết bị chạy SmolVLA native")
    parser.add_argument("--port", type=int, default=8002, help="Cổng web localhost")
    parser.add_argument("--gateway-bind", default=BIND_ADDRESS, help="IP nhận ảnh từ camera")
    parser.add_argument("--gateway-port", type=int, default=PORT, help="Cổng nhận ảnh từ camera")
    args = parser.parse_args()
    if not all(1024 <= port <= 65535 for port in (args.port, args.gateway_port)):
        parser.error("Cổng phải trong khoảng 1024–65535.")
    configure()
    native = args.model == "smolvla-9000"
    if native:
        from .native_live import NativeLiveRuntime

        runtime = NativeLiveRuntime(args.device)
    else:
        runtime = HybridRuntime()
    try:
        serve(args.port, args.gateway_bind, args.gateway_port, runtime, require_instruction=native)
    except OSError as error:
        log("LIVE", "startup_error", level=logging.ERROR, error=str(error),
            web_port=args.port, gateway=f"{args.gateway_bind}:{args.gateway_port}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

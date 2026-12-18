import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Lock


BIND_ADDRESS = "100.88.167.34"
PORT = 8765
DEBUG_DIRECTORY = Path(__file__).resolve().parent
CAMERA_PATHS = {"/frames/cam1": 1, "/frames/cam2": 2, "/frames/cam3": 3}
MAX_JPEG_BYTES = 2 * 1024 * 1024
MAX_DEBUG_IMAGES = 10
IMAGE_ID_FORMAT = "%d-%m-%Y_%H-%M-%S-%f"
VIETNAM_TIME = timezone(timedelta(hours=7))
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc).astimezone(VIETNAM_TIME)
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    captured_at_us: int
    jpeg: bytes

    @property
    def captured_at(self) -> datetime:
        return EPOCH + timedelta(microseconds=self.captured_at_us)


def debug_image_time(path: Path) -> datetime:
    try:
        return datetime.strptime(path.stem, IMAGE_ID_FORMAT).replace(tzinfo=VIETNAM_TIME)
    except ValueError:
        return datetime.fromtimestamp(path.stat().st_mtime, VIETNAM_TIME)


def save_debug_frame(folder: Path, captured_at: datetime, jpeg: bytes) -> None:
    path = folder / (captured_at.strftime(IMAGE_ID_FORMAT) + ".jpg")
    temporary = NamedTemporaryFile(dir=folder, suffix=".part", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(jpeg)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)

    images = sorted(
        (image for image in folder.glob("*.jpg") if image.is_file()),
        key=lambda image: (debug_image_time(image), image.name),
    )
    for image in images[:-MAX_DEBUG_IMAGES]:
        image.unlink(missing_ok=True)


class Receiver(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], debug_directory: Path | None):
        self.debug_directory = debug_directory
        self.frames: dict[int, Frame] = {}
        self.frames_lock = Lock()
        super().__init__(address, FrameHandler)

    def put_frame(self, camera_id: int, frame: Frame) -> None:
        with self.frames_lock:
            previous = self.frames.get(camera_id)
            if previous is not None and frame.captured_at_us <= previous.captured_at_us:
                return
            if self.debug_directory is not None:
                folder = self.debug_directory / f"images{camera_id}"
                save_debug_frame(folder, frame.captured_at, frame.jpeg)
            self.frames[camera_id] = frame
        LOGGER.info("Cam %d: nhận %d byte (%s).", camera_id, len(frame.jpeg), frame.captured_at.isoformat())

    def get_frame(self, camera_id: int) -> Frame | None:
        with self.frames_lock:
            return self.frames.get(camera_id)

    def get_frames(self) -> tuple[Frame | None, ...]:
        """Snapshot the latest frames in camera order for one inference cycle."""
        with self.frames_lock:
            return tuple(self.frames.get(camera_id) for camera_id in CAMERA_PATHS.values())


def send_frame(handler: BaseHTTPRequestHandler, frame: Frame | None) -> None:
    handler.send_response(HTTPStatus.NO_CONTENT if frame is None else HTTPStatus.OK)
    handler.send_header("Cache-Control", "no-store")
    if frame is None:
        handler.end_headers()
        return
    handler.send_header("Content-Type", "image/jpeg")
    handler.send_header("Content-Length", str(len(frame.jpeg)))
    handler.send_header("X-Captured-At-Us", str(frame.captured_at_us))
    handler.end_headers()
    handler.wfile.write(frame.jpeg)


class FrameHandler(BaseHTTPRequestHandler):
    server: Receiver

    def do_POST(self) -> None:
        camera_id = CAMERA_PATHS.get(self.path)
        if camera_id is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.headers.get_content_type() != "image/jpeg":
            self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Expected image/jpeg")
            return
        if self.headers.get("Content-Length") is None:
            self.send_error(HTTPStatus.LENGTH_REQUIRED)
            return
        try:
            length = int(self.headers["Content-Length"])
            captured_at_us = int(self.headers["X-Captured-At-Us"])
            EPOCH + timedelta(microseconds=captured_at_us)  # Validate the datetime range before saving.
        except (TypeError, ValueError, OverflowError):
            self.send_error(HTTPStatus.BAD_REQUEST, "Invalid length or capture timestamp")
            return
        if length <= 0 or captured_at_us <= 0:
            self.send_error(HTTPStatus.BAD_REQUEST, "Expected positive length and capture timestamp")
            return
        if length > MAX_JPEG_BYTES:
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return

        self.connection.settimeout(5)
        try:
            jpeg = self.rfile.read(length)
        except TimeoutError:
            self.send_error(HTTPStatus.REQUEST_TIMEOUT)
            return
        if len(jpeg) != length or not (jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")):
            self.send_error(HTTPStatus.BAD_REQUEST, "Incomplete or invalid JPEG")
            return

        try:
            self.server.put_frame(camera_id, Frame(captured_at_us, jpeg))
        except OSError:
            LOGGER.exception("Cam %d: lỗi ghi ảnh debug.", camera_id)
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Could not save debug image")
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_GET(self) -> None:
        camera_id = CAMERA_PATHS.get(self.path)
        if camera_id is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        send_frame(self, self.server.get_frame(camera_id))

    def log_message(self, message: str, *args: object) -> None:
        LOGGER.debug("%s %s", self.address_string(), message % args)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Nhận JPEG vào RAM cho VLA, có chế độ lưu ảnh debug.")
    parser.add_argument("--bind", default=BIND_ADDRESS, help="Địa chỉ IP lắng nghe")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--dir", nargs="?", const=DEBUG_DIRECTORY, type=Path, metavar="THƯ_MỤC",
                        help="Ghi JPEG debug vào images1–images3 trong thư mục này")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        with Receiver((args.bind, args.port), args.dir) as server:
            if args.dir is not None:
                for camera_id in CAMERA_PATHS.values():
                    (args.dir / f"images{camera_id}").mkdir(parents=True, exist_ok=True)
            LOGGER.info("Receiver lắng nghe tại %s:%d, chế độ %s.", args.bind, server.server_port,
                        "RAM" if args.dir is None else f"RAM + lưu vào {args.dir}")
            server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Đã dừng receiver.")
    except OSError as error:
        LOGGER.error("Receiver không khởi động được (%s).", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

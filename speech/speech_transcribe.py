from io import BytesIO
import logging
import os
from pathlib import Path
import re
from threading import Lock
import unicodedata
import wave

# AGRI_ASR_DIR giờ trỏ tới thư mục asr-models, không phải thư mục một model
MODEL_ROOT = Path(os.environ.get(
    "AGRI_ASR_DIR", Path(__file__).resolve().parents[2] / "asr-models"))
VI_DIR = "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09"
EN_DIR = "sherpa-onnx-zipformer-en-2023-04-01"
LID_DIR = "sherpa-onnx-whisper-base"
MAX_AUDIO_BYTES = 600_000
LOGGER = logging.getLogger(__name__)

NUMBERS = {
    "vi": {"một": "1", "hai": "2", "ba": "3"},
    "en": {"one": "1", "two": "2", "three": "3"},
}
BEFORE = {"vi": ("mức", "vùng", "vườn", "khu", "số"),
          "en": ("level", "zone", "area", "garden", "number")}
AFTER = {"vi": "vùng|vườn|khu", "en": "zones?|areas?|gardens?"}
AND = {"vi": "và", "en": "and"}


def normalize(text: str, language: str) -> str:
    text = unicodedata.normalize("NFC", text).lower().strip()
    numbers = NUMBERS[language]
    word = "(" + "|".join(numbers) + r")\b"
    to_digit = lambda match: numbers[match.group(1)]
    before = "|".join(rf"(?<=\b{key} )" for key in BEFORE[language])
    if language == "en":
        before += r"|(?<=\bzones )|(?<=\bareas )|(?<=\bgardens )"
    text = re.sub(f"(?:{before}){word}", to_digit, text)
    text = re.sub(rf"\b{word}(?= (?:{AFTER[language]})\b)", to_digit, text)
    text = re.sub(rf"(?<=\d {AND[language]} ){word}", to_digit, text)
    return text[:1].upper() + text[1:]


def require(*paths: Path) -> list[str]:
    # Kiểm tra trước, vì sherpa-onnx có thể thoát hẳn khi thiếu file
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(", ".join(missing))
    return [str(path) for path in paths]


def load_recognizer(folder: Path, encoder: str, decoder: str, joiner: str):
    import sherpa_onnx

    encoder, decoder, joiner, tokens = require(
        folder / encoder, folder / decoder, folder / joiner, folder / "tokens.txt")
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=encoder, decoder=decoder, joiner=joiner, tokens=tokens, num_threads=2)


def load_language_id(folder: Path):
    import sherpa_onnx

    encoder, decoder = require(
        folder / "base-encoder.int8.onnx", folder / "base-decoder.int8.onnx")
    config = sherpa_onnx.SpokenLanguageIdentificationConfig(
        whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
            encoder=encoder, decoder=decoder),
        num_threads=2)
    return sherpa_onnx.SpokenLanguageIdentification(config)


class Transcriber:
    def __init__(self, root: Path = MODEL_ROOT):
        self.lock = Lock()
        self.recognizers = {}
        self.language_id = None
        try:
            self.recognizers["vi"] = load_recognizer(
                root / VI_DIR, "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")
        except Exception as error:
            LOGGER.warning("Tắt giọng nói: %s", error)
            return
        try:  # Thiếu phần tiếng Anh thì vẫn dùng được tiếng Việt
            self.recognizers["en"] = load_recognizer(
                root / EN_DIR, "encoder-epoch-99-avg-1.int8.onnx",
                "decoder-epoch-99-avg-1.onnx", "joiner-epoch-99-avg-1.int8.onnx")
            self.language_id = load_language_id(root / LID_DIR)
        except Exception as error:
            LOGGER.warning("Chỉ nhận tiếng Việt: %s", error)

    @property
    def available(self) -> bool:
        return "vi" in self.recognizers

    def detect_language(self, rate, samples) -> str:
        if self.language_id is None:
            return "vi"
        stream = self.language_id.create_stream()
        stream.accept_waveform(rate, samples)
        detected = self.language_id.compute(stream)
        LOGGER.warning("Ngôn ngữ nhận diện: %s", detected)
        return "en" if detected == "en" else "vi"  # ngôn ngữ khác về tiếng Việt

    def transcribe(self, data: bytes) -> str:
        import numpy as np

        with wave.open(BytesIO(data)) as audio:
            if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                raise ValueError("Cần WAV mono 16-bit.")
            rate = audio.getframerate()
            pcm = audio.readframes(audio.getnframes())
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        with self.lock:
            language = self.detect_language(rate, samples)
            recognizer = self.recognizers[language]
            stream = recognizer.create_stream()
            stream.accept_waveform(rate, samples)
            recognizer.decode_stream(stream)
            return normalize(stream.result.text, language)


def handle_transcribe(handler, transcriber):
    if transcriber is None or not transcriber.available:
        return handler.send_json(503, {"error": "Chưa có model giọng nói."})
    try:
        if handler.headers.get_content_type() != "audio/wav":
            raise ValueError("Content-Type phải là audio/wav.")
        length = int(handler.headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_AUDIO_BYTES:
            raise ValueError("Đoạn thu âm rỗng hoặc quá dài.")
        handler.connection.settimeout(5)
        text = transcriber.transcribe(handler.rfile.read(length))
    except TimeoutError:
        return handler.send_json(408, {"error": "Hết thời gian nhận âm thanh."})
    except (ValueError, EOFError, wave.Error) as error:
        return handler.send_json(400, {"error": str(error)})
    return handler.send_json(200, {"text": text})
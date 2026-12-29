"""Лёгкое воспроизведение записи для окна проверки.

Запись декодируется один раз (faster_whisper.audio.decode_audio, 16 кГц моно — для речи
достаточно) и хранится как int16: 90 минут ≈ 170 МБ. Звук выводит sounddevice (PortAudio
поставляется вместе с колесом под Windows), поток открывается только во время игры.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

SAMPLE_RATE = 16_000


def playback_available() -> bool:
    try:
        import sounddevice  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def load_samples(path: str) -> Any:
    """Декодирует файл в int16 моно 16 кГц."""
    import numpy as np
    from faster_whisper.audio import decode_audio

    audio = decode_audio(path, sampling_rate=SAMPLE_RATE)
    return np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)


class AudioPlayer:
    """Play/pause/seek поверх массива сэмплов. stream_factory подменяется в тестах."""

    def __init__(
        self,
        samples: Any,
        sample_rate: int = SAMPLE_RATE,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._samples = samples
        self._rate = sample_rate
        self._pos = 0
        self._stop_at: int | None = None
        self._lock = threading.Lock()
        self._stream: Any = None
        self._playing = False
        self._factory = stream_factory

    @property
    def duration(self) -> float:
        return len(self._samples) / self._rate

    @property
    def playing(self) -> bool:
        return self._playing

    def position(self) -> float:
        with self._lock:
            return self._pos / self._rate

    def seek(self, seconds: float) -> None:
        with self._lock:
            self._pos = max(0, min(len(self._samples), int(seconds * self._rate)))

    def play(self, start: float | None = None, stop: float | None = None) -> None:
        """Играет с позиции start (или текущей) до stop (или до конца)."""
        if start is not None:
            self.seek(start)
        with self._lock:
            self._stop_at = None if stop is None else int(stop * self._rate)
            if self._pos >= len(self._samples):
                self._pos = 0
        if self._stream is not None and not self._playing:
            self._close_stream()  # доигравший поток PortAudio повторно не запускается
        if self._stream is None:
            self._stream = self._open_stream()
            self._stream.start()
        self._playing = True

    def pause(self) -> None:
        self._playing = False
        self._close_stream()

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()

    def toggle(self) -> bool:
        """Space: пауза или продолжение. Возвращает новое состояние «играет»."""
        if self._playing:
            self.pause()
        else:
            self.play()
        return self._playing

    def close(self) -> None:
        self.pause()

    def _open_stream(self) -> Any:
        factory = self._factory
        if factory is None:
            import sounddevice

            factory = sounddevice.OutputStream
        return factory(
            samplerate=self._rate,
            channels=1,
            dtype="int16",
            callback=self._callback,
            finished_callback=self._on_finished,
        )

    def fill(self, out: Any, frames: int) -> bool:
        """Копирует следующие frames сэмплов в out[:, 0]; False — дальше играть нечего."""
        with self._lock:
            end = len(self._samples)
            if self._stop_at is not None:
                end = min(end, self._stop_at)
            take = max(0, min(frames, end - self._pos))
            out[:take, 0] = self._samples[self._pos : self._pos + take]
            out[take:, 0] = 0
            self._pos += take
            return take == frames and self._pos < end

    def _callback(self, outdata: Any, frames: int, _time: Any, _status: Any) -> None:
        if not self.fill(outdata, frames):
            import sounddevice

            raise sounddevice.CallbackStop

    def _on_finished(self) -> None:
        # Поток доиграл сам (конец файла или stop) — закрывать его будет pause() из GUI.
        self._playing = False

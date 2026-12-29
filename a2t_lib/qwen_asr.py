"""Qwen3-ASR (Alibaba, Apache-2.0) — распознаватель для голосования и второго мнения.

Устроен иначе, чем GigaAM (аудиоэнкодер + языковая модель, другой корпус), поэтому
его ошибки редко совпадают с ошибками GigaAM, хотя самих ошибок на русском больше.
Работает локально.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from a2t_lib.models import hf_snapshot

DEFAULT_QWEN_MODEL = "Qwen/Qwen3-ASR-1.7B-hf"
# Нативная поддержка Qwen3-ASR появилась в transformers 5.13.
MIN_TRANSFORMERS = (5, 13)
# Фрагменты до 22 с — это ~60 слов; запас на длинные слова и пунктуацию.
MAX_NEW_TOKENS = 256


def transformers_ready() -> bool:
    from importlib.metadata import PackageNotFoundError, version

    try:
        parts = version("transformers").split(".")[:2]
        return tuple(int(p) for p in parts) >= MIN_TRANSFORMERS
    except (PackageNotFoundError, ValueError):
        return False


class QwenTranscriber:
    """Пакетное распознавание массивов 16 кГц с принудительным русским языком."""

    def __init__(self, model_id: str = DEFAULT_QWEN_MODEL, *, device: str | None = None):
        if not transformers_ready():
            raise RuntimeError(
                "Для третьей модели нужен transformers ≥ 5.13. Запустите setup_accuracy.bat."
            )
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        # Скачанная модель открывается с диска, без обращений к Hugging Face.
        source = str(hf_snapshot(model_id) or model_id)
        self.processor = AutoProcessor.from_pretrained(source)
        # Генерация по пакету: дополнение слева, иначе ответы съезжают.
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForMultimodalLM.from_pretrained(source, dtype=dtype).to(device)
        self.model.eval()
        self.model_id = model_id

    def transcribe(self, batch: Sequence[Any]) -> list[str]:
        import numpy as np
        import torch

        audio = [np.ascontiguousarray(samples, dtype=np.float32) for samples in batch]
        inputs = self.processor.apply_transcription_request(audio, language=["ru"] * len(audio)).to(
            self.model.device, self.model.dtype
        )
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        generated = output[:, inputs["input_ids"].shape[1] :]
        texts = self.processor.decode(generated, return_format="transcription_only")
        return [str(text).strip() for text in texts]

    def close(self) -> None:
        del self.model
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

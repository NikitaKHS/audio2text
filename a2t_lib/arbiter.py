"""Локальная LLM-сверка спорных мест: выбор одного из вариантов распознавания по смыслу.

LLM ничего не пишет сама — только выбирает букву готового варианта. Так она не может
добавить в расшифровку то, чего не слышала ни одна модель. Выбор помечается в review:
это догадка по контексту, а не прослушивание.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from a2t_lib.models import hf_snapshot

DEFAULT_ARBITER_MODEL = "Qwen/Qwen3.5-4B"
LETTERS = "ABC"
# Сколько соседних фрагментов показывать модели с каждой стороны.
CONTEXT_CHUNKS = 2
_CYRILLIC = str.maketrans("АВС", "ABC")

_INSTRUCTION = (
    "Ты помогаешь вычитывать расшифровку живого разговора на русском языке. "
    "Несколько систем распознавания речи по-разному услышали один и тот же фрагмент. "
    "Выбери вариант, который вернее всего передаёт сказанное: слова должны согласовываться "
    "между собой и с контекстом. Разговорная речь бывает оборванной и неграмотной — "
    "не выбирай вариант только за то, что он глаже. Ответь одной буквой."
)


def build_prompt(candidates: Sequence[str], before: Sequence[str], after: Sequence[str]) -> str:
    lines = [_INSTRUCTION, ""]
    if before:
        lines += ["Перед фрагментом:", " ".join(before), ""]
    lines.append("Варианты фрагмента:")
    lines += [f"{LETTERS[i]}: {text}" for i, text in enumerate(candidates)]
    if after:
        lines += ["", "После фрагмента:", " ".join(after)]
    lines += ["", "Ответ (одна буква):"]
    return "\n".join(lines)


def parse_choice(answer: str, count: int) -> int | None:
    """Индекс выбранного варианта или None, если ответ не похож на букву варианта."""
    text = answer.strip().upper()
    first = re.match(r"[\W_]*(\w+)", text)
    # Модель может ответить кириллической «А»/«В»/«С» — они выглядят так же.
    token = first.group(1).translate(_CYRILLIC) if first else ""
    if len(token) != 1:
        found = re.search(r"(?<![A-Z])([A-Z])(?![A-Z])", text)
        token = found.group(1) if found else ""
    index = LETTERS.find(token) if token else -1
    return index if 0 <= index < count else None


class Arbiter:
    def __init__(self, model_id: str = DEFAULT_ARBITER_MODEL, *, device: str | None = None):
        import torch
        from transformers import AutoConfig, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        # Скачанная модель открывается с диска, без обращений к Hugging Face.
        source = str(hf_snapshot(model_id) or model_id)
        config = AutoConfig.from_pretrained(source)
        architectures = getattr(config, "architectures", None) or []
        # Qwen3.5 выпущен как мультимодальный; текст он понимает той же моделью.
        if any("ConditionalGeneration" in name for name in architectures):
            from transformers import AutoModelForImageTextToText as AutoModel
        else:
            from transformers import AutoModelForCausalLM as AutoModel
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model: Any = AutoModel.from_pretrained(source, dtype=dtype).to(device)
        self.model.eval()
        self.model_id = model_id

    def choose(
        self, candidates: Sequence[str], before: Sequence[str], after: Sequence[str]
    ) -> int | None:
        import torch

        messages = [{"role": "user", "content": build_prompt(candidates, before, after)}]
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:  # шаблон без режима рассуждений
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=4, do_sample=False)
        answer = self.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        return parse_choice(answer, len(candidates))

    def close(self) -> None:
        del self.model
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

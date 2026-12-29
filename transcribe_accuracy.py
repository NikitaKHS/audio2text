"""CLI высокоточной русской транскрибации: модели GigaAM проверяют друг друга."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from a2t_lib.accuracy import (
    DEFAULT_PRIMARY_MODEL,
    DEFAULT_VERIFY_MODEL,
    VERIFY_MODELS,
    VOTER_MODELS,
    transcribe_high_accuracy,
)
from a2t_lib.arbiter import DEFAULT_ARBITER_MODEL
from a2t_lib.diarize import ENGINES, DiarizationOptions, clean_names
from a2t_lib.models import PROFILES, find_profile
from a2t_lib.timestamps import format_ts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Высокоточная локальная RU-транскрибация: модели GigaAM проверяют друг друга"
    )
    parser.add_argument("audio", nargs="+", type=Path, help="Один или несколько аудиофайлов")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--corrections", type=Path, help="JSON с подтверждёнными исправлениями")
    parser.add_argument("--agreement-threshold", type=float, default=0.86)
    parser.add_argument("--dictionary", type=Path, help="JSON глобального словаря замен")
    parser.add_argument(
        "--batch-size", type=int, help="Фрагментов за проход (по умолчанию 8 на GPU, 1 на CPU)"
    )
    parser.add_argument(
        "--profile",
        choices=[profile.id for profile in PROFILES],
        help="Готовый набор моделей вместо --primary-model, --verify-model и --vote: "
        + "; ".join(f"{p.id} — {p.title}" for p in PROFILES),
    )
    parser.add_argument(
        "--verify-model",
        choices=list(VERIFY_MODELS),
        default=DEFAULT_VERIFY_MODEL,
        help="Проверочная модель GigaAM",
    )
    parser.add_argument(
        "--primary-model",
        default=DEFAULT_PRIMARY_MODEL,
        help="Основная модель GigaAM или путь к дообученному .ckpt (finetune_gigaam.py)",
    )
    parser.add_argument(
        "--vote",
        nargs="+",
        choices=list(VOTER_MODELS),
        default=[],
        metavar="МОДЕЛЬ",
        help=f"Одна или две модели, которые голосуют вместе с ними: {', '.join(VOTER_MODELS)}",
    )
    parser.add_argument(
        "--llm-check",
        action="store_true",
        help="Локальная LLM выбирает вариант в оставшихся спорных местах",
    )
    parser.add_argument("--llm-model", default=DEFAULT_ARBITER_MODEL, help="Модель LLM-сверки")
    parser.add_argument("--diarize", action="store_true", help="Разделять по говорящим")
    parser.add_argument(
        "--diarizer",
        choices=["auto", *ENGINES],
        default="auto",
        help="Чем разделять голоса: nemotron (по умолчанию) или pyannote (setup_diarization.bat)",
    )
    parser.add_argument(
        "--num-speakers",
        default="auto",
        help="Число говорящих или auto — сама выберет 2 или 3 (по умолчанию auto)",
    )
    parser.add_argument(
        "--speaker-names",
        default="",
        help="Имена через запятую в порядке первого появления, например «Психолог,Клиент»",
    )
    return parser


def _num_speakers(value: str) -> int | None:
    if value.strip().lower() == "auto":
        return None
    number = int(value)
    if number < 1:
        raise ValueError(value)
    return number


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0 <= args.agreement_threshold <= 1:
        print("agreement-threshold должен быть от 0 до 1", file=sys.stderr)
        return 2
    diarization = None
    if args.diarize:
        try:
            num_speakers = _num_speakers(args.num_speakers)
        except ValueError:
            print("num-speakers: целое число от 1 или auto", file=sys.stderr)
            return 2
        names = clean_names(args.speaker_names.split(","))
        diarization = DiarizationOptions(
            enabled=True, num_speakers=num_speakers, speaker_names=names, engine=args.diarizer
        )
    primary, verify = args.primary_model, args.verify_model
    voters = args.vote
    if profile := find_profile(args.profile or ""):
        primary, verify, voters = profile.primary, profile.verify, profile.voters
    for audio in args.audio:
        print(f"\n=== {audio.name}: высокоточная RU-транскрибация ===", flush=True)

        def report(done: int, total: int, seconds: float) -> None:
            if done == total or done == 1 or done % 10 == 0:
                print(
                    f"{done}/{total} ({done / total:.0%}) · до {format_ts(seconds)}",
                    flush=True,
                )

        try:
            paths = transcribe_high_accuracy(
                audio,
                output_dir=args.output_dir,
                corrections_path=args.corrections,
                agreement_threshold=args.agreement_threshold,
                primary_model_name=primary,
                verify_model_name=verify,
                voter_names=voters,
                arbiter_model_name=args.llm_model if args.llm_check else None,
                dictionary_path=args.dictionary,
                batch_size=args.batch_size,
                diarization=diarization,
                progress=report,
                log=lambda message: print(message, flush=True),
            )
        except Exception as exc:
            print(f"Ошибка: {exc}", file=sys.stderr)
            return 1
        print(f"Готово: {paths['txt']}")
        print(f"Проверить: {paths['review']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

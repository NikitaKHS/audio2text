"""Дообучение GigaAM на своих записях: подготовка набора, обучение, сравнение WER.

    prepare  — режет записи на фрагменты по SRT и подписывает вычитанным текстом
    train    — запускает train_utils/train.py GigaAM (закреплённый коммит) на этом наборе
    eval     — сравнивает WER базовой и дообученной модели на проверочной части

Пример:
    python finetune_gigaam.py prepare --item rec.m4a rec_high_accuracy.srt rec.txt ...
    python finetune_gigaam.py train
    python finetune_gigaam.py eval --model v3_e2e_rnnt --model models/finetuned/best.ckpt
"""

from __future__ import annotations

import argparse
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from a2t_lib.accuracy import DEFAULT_PRIMARY_MODEL
from a2t_lib.finetune_data import (
    build_pairs,
    export_pairs,
    parse_srt,
    proofread_tokens,
    read_manifest,
    word_error_rate,
    write_manifest,
)
from a2t_lib.models import GIGAAM_COMMIT

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "models" / "finetune_data"
OUTPUT_DIR = ROOT / "models" / "finetuned"
SOURCE_DIR = ROOT / "models" / "gigaam_src"
TRAIN_DEPENDENCIES = ("editdistance", "tensorboard")


def prepare(args: argparse.Namespace) -> int:
    if not args.item:
        print("Нужен хотя бы один --item АУДИО SRT ВЫЧИТКА", file=sys.stderr)
        return 2
    out: Path = args.out
    if (out / "audio").exists():
        shutil.rmtree(out / "audio")
    train_rows: list[tuple[str, float, str]] = []
    val_rows: list[tuple[str, float, str]] = []
    val_from = len(args.item) - args.val
    for n, (audio, srt, text) in enumerate(args.item):
        audio, srt, text = Path(audio), Path(srt), Path(text)
        cues = parse_srt(srt.read_text(encoding="utf-8"))
        pairs = build_pairs(cues, proofread_tokens(text.read_text(encoding="utf-8")))
        fixed = sum(p.text.casefold() != p.recognised.casefold() for p in pairs)
        rows = export_pairs(audio, pairs, out, f"{n:02d}")
        target = val_rows if n >= val_from else train_rows
        target.extend(rows)
        minutes = sum(p.duration for p in pairs) / 60
        part = "проверка" if n >= val_from else "обучение"
        print(
            f"{audio.name}: {len(pairs)}/{len(cues)} фрагментов, {minutes:.0f} мин, "
            f"исправлено вычиткой {fixed} — {part}"
        )
    write_manifest(out / "manifest_train.tsv", train_rows)
    write_manifest(out / "manifest_val.tsv", val_rows or train_rows[-50:])
    hours = sum(d for _, d, _ in train_rows) / 3600
    print(f"\nОбучающий набор: {len(train_rows)} фрагментов, {hours:.1f} ч → {out}")
    if hours < 3:
        print("Мало данных: заметного выигрыша обычно нет меньше чем на 3–5 часах.")
    return 0


def _ensure_sources() -> Path:
    """train_utils GigaAM того же коммита, что и установленный пакет."""
    # Папка на каждый коммит: после обновления GigaAM старые скрипты не подхватятся.
    train_utils = SOURCE_DIR / GIGAAM_COMMIT[:12] / "train_utils"
    if (train_utils / "train.py").exists():
        return train_utils
    url = f"https://github.com/salute-developers/GigaAM/archive/{GIGAAM_COMMIT}.zip"
    print(f"Загрузка train_utils GigaAM ({GIGAAM_COMMIT[:7]})…")
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    prefix = f"GigaAM-{GIGAAM_COMMIT}/train_utils/"
    for name in archive.namelist():
        if name.startswith(prefix) and not name.endswith("/"):
            target = train_utils / name[len(prefix) :]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
    return train_utils


def train(args: argparse.Namespace) -> int:
    from importlib.util import find_spec

    missing = [name for name in TRAIN_DEPENDENCIES if find_spec(name) is None]
    if missing:
        print(
            f"Не хватает пакетов: {', '.join(missing)}. Установите: "
            f"python -m pip install -r requirements-finetune.txt",
            file=sys.stderr,
        )
        return 2
    train_manifest = args.data / "manifest_train.tsv"
    val_manifest = args.data / "manifest_val.tsv"
    if not train_manifest.exists():
        print("Сначала подготовьте набор: finetune_gigaam.py prepare …", file=sys.stderr)
        return 2
    train_utils = _ensure_sources()
    rnnt = "rnnt" in args.model
    command = [
        sys.executable,
        "train.py",
        "--model_name", args.model,
        "--train_manifest", str(train_manifest.resolve()),
        "--val_manifest", str(val_manifest.resolve()),
        "--output_dir", str(args.out.resolve()),
        "--max_epochs", str(args.epochs),
        "--val_check_interval", "0.5",
        "--lr", str(args.lr if args.lr else 2e-5 if rnnt else 8e-5),
        "--batch_size", "8" if rnnt else "32",
        "--eval_batch_size", "16",
        "--max_duration", "25",
        # На Windows процессы-загрузчики DataLoader только мешают.
        "--num_workers", "0",
        "--precision", "bf16-mixed",
        "--activation_checkpointing",
    ]  # fmt: skip
    if rnnt:
        command += ["--accumulate_grad_batches", "2", "--rnnt_subbatch_size", "2"]
    print("Обучение:", " ".join(command[1:]))
    result = subprocess.run(command, cwd=train_utils, check=False)
    if result.returncode == 0:
        print(
            f"\nЧекпоинты: {args.out}. Сравните с базовой моделью:\n"
            f"python finetune_gigaam.py eval --model {args.model} --model <путь к .ckpt>"
        )
    return result.returncode


def evaluate(args: argparse.Namespace) -> int:
    from a2t_lib.accuracy import _transcribe_batch, default_batch_size, load_gigaam

    rows = read_manifest(args.data / "manifest_val.tsv")
    if not rows:
        print("Проверочный манифест пуст", file=sys.stderr)
        return 2
    from faster_whisper.audio import decode_audio

    audio = [decode_audio(str(path), sampling_rate=16_000) for path, _, _ in rows]
    references = [text for _, _, text in rows]
    for name in args.model or [DEFAULT_PRIMARY_MODEL]:
        model = load_gigaam(name)
        size = default_batch_size(model)
        hypotheses: list[str] = []
        for i in range(0, len(audio), size):
            hypotheses += [r.text for r in _transcribe_batch(model, audio[i : i + size])]
        print(f"WER {word_error_rate(references, hypotheses):.2%} — {name} ({len(rows)} фрагм.)")
        del model
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Дообучение GigaAM на своих записях")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Собрать набор из записей, SRT и вычитки")
    p.add_argument(
        "--item",
        nargs=3,
        action="append",
        metavar=("AUDIO", "SRT", "TEXT"),
        help="Запись, её *_high_accuracy.srt и вычитанный TXT (можно повторять)",
    )
    p.add_argument("--val", type=int, default=1, help="Сколько последних записей на проверку")
    p.add_argument("--out", type=Path, default=DATA_DIR)
    t = sub.add_parser("train", help="Дообучить модель")
    t.add_argument("--model", default=DEFAULT_PRIMARY_MODEL)
    t.add_argument("--data", type=Path, default=DATA_DIR)
    t.add_argument("--out", type=Path, default=OUTPUT_DIR)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float)
    e = sub.add_parser("eval", help="WER моделей на проверочной части")
    e.add_argument("--model", action="append", help="Имя или путь к .ckpt (можно повторять)")
    e.add_argument("--data", type=Path, default=DATA_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare" and args.item and not 0 <= args.val < len(args.item):
        print("--val должен быть меньше числа записей", file=sys.stderr)
        return 2
    return {"prepare": prepare, "train": train, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

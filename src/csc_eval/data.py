from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path


IGNORED_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".venv",
    "outputs",
}

IGNORED_FILE_NAMES = {
    "eval_results.txt",
}


@dataclass(frozen=True)
class DatasetSample:
    dataset_path: Path
    line_no: int
    source: str
    target: str


@dataclass(frozen=True)
class DatasetLoadResult:
    path: Path
    samples: list[DatasetSample]
    malformed_lines: int
    empty_lines: int


def compact_spaced_text(text: str) -> str:
    return "".join(text.strip().split())


def resolve_dataset_paths(dataset_arg: str) -> list[Path]:
    dataset_path = Path(dataset_arg).expanduser().resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    if dataset_path.is_file():
        if dataset_path.suffix.lower() != ".txt":
            raise ValueError(f"Only .txt dataset files are supported: {dataset_path}")
        return [dataset_path]

    discovered_files: list[Path] = []
    for candidate in dataset_path.rglob("*.txt"):
        if candidate.name in IGNORED_FILE_NAMES:
            continue
        if any(part in IGNORED_DIR_NAMES for part in candidate.parts):
            continue
        discovered_files.append(candidate.resolve())

    return sorted(discovered_files)


def load_dataset(path: Path, logger: logging.Logger) -> DatasetLoadResult:
    samples: list[DatasetSample] = []
    malformed_lines = 0
    empty_lines = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped_line = raw_line.rstrip("\n")
            if not stripped_line.strip():
                empty_lines += 1
                continue

            parts = stripped_line.split("\t")
            if len(parts) != 2:
                malformed_lines += 1
                logger.warning(
                    "Malformed dataset line skipped: %s:%d | content=%r",
                    path,
                    line_no,
                    stripped_line[:200],
                )
                continue

            source = compact_spaced_text(parts[0])
            target = compact_spaced_text(parts[1])
            if not source or not target:
                malformed_lines += 1
                logger.warning(
                    "Empty source/target after de-spacing, skipped: %s:%d",
                    path,
                    line_no,
                )
                continue

            samples.append(
                DatasetSample(
                    dataset_path=path,
                    line_no=line_no,
                    source=source,
                    target=target,
                )
            )

    return DatasetLoadResult(
        path=path,
        samples=samples,
        malformed_lines=malformed_lines,
        empty_lines=empty_lines,
    )

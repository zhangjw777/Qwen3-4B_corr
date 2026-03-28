from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Any, Iterable, Sequence

import numpy as np

from Metrics import Metrics

from .data import DatasetLoadResult, DatasetSample, load_dataset, resolve_dataset_paths
from .inference import CopySourcePredictor, DEFAULT_MODEL_NAME, DEFAULT_PROMPT_PREFIX, HFPredictor, build_user_prompt
from .extract import extract_prediction


LOGGER_NAME = "csc_eval"


@dataclass(frozen=True)
class EvalConfig:
    dataset: str
    model_name: str
    max_seq: int
    batch_size: int
    max_new_tokens: int
    generation_buffer: int
    device: str
    torch_dtype: str
    prompt_prefix: str
    output_dir: Path
    results_file: Path
    limit: int | None
    seed: int
    dry_run: bool
    trust_remote_code: bool
    attn_implementation: str | None
    log_level: str


class AnomalyWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle = path.open("a", encoding="utf-8")

    def write(self, payload: dict[str, Any]) -> None:
        self._handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Chinese CSC datasets with twnlp/ChineseErrorCorrector3-4B.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="A .txt file or a directory containing .txt datasets.",
    )
    parser.add_argument(
        "--model_name",
        default=DEFAULT_MODEL_NAME,
        help="Hugging Face model name or local model path.",
    )
    parser.add_argument(
        "--max_seq",
        type=int,
        required=True,
        help="Skip samples whose source sentence length exceeds this value.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Inference batch size. Default is 1 for stability.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Upper bound for generated tokens per sample.",
    )
    parser.add_argument(
        "--generation_buffer",
        type=int,
        default=16,
        help="Additional tokens reserved beyond source length when decoding.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help='Model device. Use "auto" for device_map=auto, or pass values like "cuda:0" / "cpu".',
    )
    parser.add_argument(
        "--torch_dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Torch dtype used when loading the model.",
    )
    parser.add_argument(
        "--prompt_prefix",
        default=DEFAULT_PROMPT_PREFIX,
        help="User prompt prefix prepended before the source sentence.",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs",
        help="Directory for per-run logs and machine-readable summaries.",
    )
    parser.add_argument(
        "--results_file",
        default="eval_results.txt",
        help="Human-readable evaluation summary file. Results are appended.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="If set, only the first N parsed samples of each file are evaluated.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible inference.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Do not load a real model. Copy the source sentence as prediction for smoke testing.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Forwarded to AutoTokenizer/AutoModelForCausalLM.from_pretrained.",
    )
    parser.add_argument(
        "--attn_implementation",
        default=None,
        help='Optional attention implementation, e.g. "flash_attention_2" or "sdpa".',
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser


def configure_logger(log_path: Path, log_level: str) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def chunked(items: Sequence[DatasetSample], batch_size: int) -> Iterable[Sequence[DatasetSample]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def metric_dict(values: tuple[float, float, float, float]) -> dict[str, float]:
    precision, recall, f1, fpr = values
    return {
        "p": float(precision),
        "r": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
    }


def truncate_text(text: str, limit: int = 200) -> str:
    compact = text.replace("\n", "\\n")
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."


def write_anomaly(
    anomaly_writer: AnomalyWriter,
    sample: DatasetSample,
    reason: str,
    raw_output: str,
    prediction: str,
    notes: Sequence[str],
    error: str | None = None,
) -> None:
    anomaly_writer.write(
        {
            "dataset_path": str(sample.dataset_path),
            "line_no": sample.line_no,
            "source": sample.source,
            "target": sample.target,
            "prediction": prediction,
            "reason": reason,
            "notes": list(notes),
            "raw_output_preview": truncate_text(raw_output, limit=400),
            "error": error,
        }
    )


def predict_with_retry(
    predictor: CopySourcePredictor | HFPredictor,
    batch: Sequence[DatasetSample],
    logger: logging.Logger,
) -> list[tuple[DatasetSample, str, str | None]]:
    sources = [sample.source for sample in batch]
    try:
        raw_outputs = predictor.predict_batch(sources)
        if len(raw_outputs) != len(batch):
            raise RuntimeError(
                f"Predictor returned {len(raw_outputs)} outputs for batch size {len(batch)}."
            )
        return [(sample, raw_output, None) for sample, raw_output in zip(batch, raw_outputs)]
    except Exception as exc:  # pragma: no cover
        logger.warning(
            "Batch inference failed for %d sample(s): %s. Retrying one by one.",
            len(batch),
            exc,
        )
        if len(batch) == 1:
            return [(batch[0], "", str(exc))]

    recovered_outputs: list[tuple[DatasetSample, str, str | None]] = []
    for sample in batch:
        try:
            raw_output = predictor.predict_batch([sample.source])[0]
            recovered_outputs.append((sample, raw_output, None))
        except Exception as exc:  # pragma: no cover
            recovered_outputs.append((sample, "", str(exc)))
    return recovered_outputs


def evaluate_one_file(
    load_result: DatasetLoadResult,
    config: EvalConfig,
    predictor: CopySourcePredictor | HFPredictor,
    logger: logging.Logger,
    anomaly_writer: AnomalyWriter,
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    file_start = time.perf_counter()
    dataset_path = load_result.path
    samples = load_result.samples[: config.limit] if config.limit is not None else load_result.samples

    valid_samples: list[DatasetSample] = []
    note_counter: Counter[str] = Counter()
    skipped_too_long = 0
    skipped_gold_length_mismatch = 0

    for sample in samples:
        if len(sample.source) != len(sample.target):
            skipped_gold_length_mismatch += 1
            logger.warning(
                "Gold length mismatch skipped: %s:%d | src_len=%d trg_len=%d",
                dataset_path,
                sample.line_no,
                len(sample.source),
                len(sample.target),
            )
            write_anomaly(
                anomaly_writer=anomaly_writer,
                sample=sample,
                reason="gold_length_mismatch",
                raw_output="",
                prediction=sample.source,
                notes=("gold_length_mismatch",),
            )
            continue

        if len(sample.source) > config.max_seq:
            skipped_too_long += 1
            logger.info(
                "Skip overlong sample: %s:%d | src_len=%d max_seq=%d",
                dataset_path,
                sample.line_no,
                len(sample.source),
                config.max_seq,
            )
            write_anomaly(
                anomaly_writer=anomaly_writer,
                sample=sample,
                reason="skip_too_long",
                raw_output="",
                prediction=sample.source,
                notes=("skip_too_long",),
            )
            continue

        valid_samples.append(sample)

    src_sents: list[str] = []
    trg_sents: list[str] = []
    prd_sents: list[str] = []

    for batch in chunked(valid_samples, max(config.batch_size, 1)):
        for sample, raw_output, error_message in predict_with_retry(predictor, batch, logger):
            if error_message is not None:
                note_counter.update(["inference_error", "fallback_to_source"])
                logger.error(
                    "Inference failed after retry: %s:%d | error=%s",
                    sample.dataset_path,
                    sample.line_no,
                    error_message,
                )
                write_anomaly(
                    anomaly_writer=anomaly_writer,
                    sample=sample,
                    reason="inference_error",
                    raw_output=raw_output,
                    prediction=sample.source,
                    notes=("inference_error", "fallback_to_source"),
                    error=error_message,
                )
                prediction = sample.source
            else:
                prompt_text = build_user_prompt(sample.source, config.prompt_prefix)
                extraction = extract_prediction(
                    raw_text=raw_output,
                    source=sample.source,
                    prompt_text=prompt_text,
                )
                prediction = extraction.prediction
                note_counter.update(extraction.notes)

                should_log_anomaly = extraction.used_fallback or bool(extraction.notes)
                if should_log_anomaly:
                    logger.warning(
                        "Output anomaly: %s:%d | tag=%s notes=%s raw=%s",
                        sample.dataset_path,
                        sample.line_no,
                        extraction.selected_tag,
                        ",".join(extraction.notes) or "none",
                        truncate_text(raw_output),
                    )
                    write_anomaly(
                        anomaly_writer=anomaly_writer,
                        sample=sample,
                        reason="output_anomaly",
                        raw_output=raw_output,
                        prediction=prediction,
                        notes=extraction.notes,
                    )

            src_sents.append(sample.source)
            trg_sents.append(sample.target)
            prd_sents.append(prediction)

    sentence_detect = metric_dict(Metrics.compute_sentence_detect(src_sents, trg_sents, prd_sents)) if src_sents else None
    sentence_correct = metric_dict(Metrics.compute_sentence_correct(src_sents, trg_sents, prd_sents)) if src_sents else None
    char_detect = metric_dict(Metrics.compute_char_detect(src_sents, trg_sents, prd_sents)) if src_sents else None
    char_correct = metric_dict(Metrics.compute_char_correct(src_sents, trg_sents, prd_sents)) if src_sents else None

    report = {
        "dataset_path": str(dataset_path),
        "parsed_samples": len(samples),
        "evaluated_samples": len(src_sents),
        "empty_lines": load_result.empty_lines,
        "malformed_lines": load_result.malformed_lines,
        "skipped_too_long": skipped_too_long,
        "skipped_gold_length_mismatch": skipped_gold_length_mismatch,
        "anomaly_counts": dict(sorted(note_counter.items())),
        "sentence_detect": sentence_detect,
        "sentence_correct": sentence_correct,
        "char_detect": char_detect,
        "char_correct": char_correct,
        "elapsed_seconds": round(time.perf_counter() - file_start, 3),
    }
    return report, src_sents, trg_sents, prd_sents


def format_metric_block(metric_name: str, values: dict[str, float] | None) -> list[str]:
    if values is None:
        return [f"  {metric_name}: N/A"]
    return [
        f"  {metric_name}: P={values['p']:.6f} R={values['r']:.6f} F1={values['f1']:.6f} FPR={values['fpr']:.6f}"
    ]


def write_results_text(
    summary: dict[str, Any],
    results_file: Path,
) -> None:
    lines: list[str] = []
    lines.append(f"===== Run {summary['run_id']} =====")
    lines.append(f"timestamp: {summary['timestamp']}")
    lines.append(f"dataset_arg: {summary['config']['dataset']}")
    lines.append(f"resolved_files: {len(summary['resolved_files'])}")
    lines.append(f"model_name: {summary['config']['model_name']}")
    lines.append(f"prompt_prefix: {summary['config']['prompt_prefix']}")
    lines.append(f"max_seq: {summary['config']['max_seq']}")
    lines.append(f"batch_size: {summary['config']['batch_size']}")
    lines.append(f"max_new_tokens: {summary['config']['max_new_tokens']}")
    lines.append(f"generation_buffer: {summary['config']['generation_buffer']}")
    lines.append(f"device: {summary['config']['device']}")
    lines.append(f"torch_dtype: {summary['config']['torch_dtype']}")
    lines.append(f"seed: {summary['config']['seed']}")
    lines.append(f"dry_run: {summary['config']['dry_run']}")
    lines.append(f"log_file: {summary['log_file']}")
    lines.append(f"anomalies_file: {summary['anomalies_file']}")
    lines.append(f"summary_json: {summary['summary_json']}")
    lines.append("")
    lines.append("Per-file Results:")

    for report in summary["reports"]:
        lines.append(f"- dataset: {report['dataset_path']}")
        lines.append(
            "  counts: "
            f"parsed={report['parsed_samples']} evaluated={report['evaluated_samples']} "
            f"empty={report['empty_lines']} malformed={report['malformed_lines']} "
            f"skip_too_long={report['skipped_too_long']} "
            f"skip_gold_length_mismatch={report['skipped_gold_length_mismatch']}"
        )
        lines.append(f"  elapsed_seconds: {report['elapsed_seconds']:.3f}")
        anomaly_counts = report["anomaly_counts"] or {}
        lines.append(f"  anomaly_counts: {json.dumps(anomaly_counts, ensure_ascii=False)}")
        lines.extend(format_metric_block("sentence_detect", report["sentence_detect"]))
        lines.extend(format_metric_block("sentence_correct", report["sentence_correct"]))
        lines.extend(format_metric_block("char_detect", report["char_detect"]))
        lines.extend(format_metric_block("char_correct", report["char_correct"]))
        lines.append("")

    lines.append("Overall:")
    lines.append(
        "  counts: "
        f"evaluated={summary['overall']['evaluated_samples']} "
        f"files={len(summary['reports'])}"
    )
    lines.extend(format_metric_block("sentence_detect", summary["overall"]["sentence_detect"]))
    lines.extend(format_metric_block("sentence_correct", summary["overall"]["sentence_correct"]))
    lines.extend(format_metric_block("char_detect", summary["overall"]["char_detect"]))
    lines.extend(format_metric_block("char_correct", summary["overall"]["char_correct"]))
    lines.append("")

    with results_file.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
        handle.write("\n")


def run_evaluation(config: EvalConfig) -> dict[str, Any]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = config.output_dir.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "run.log"
    anomalies_path = run_dir / "anomalies.jsonl"
    summary_json_path = run_dir / "summary.json"

    logger = configure_logger(log_path=log_path, log_level=config.log_level)
    set_random_seed(config.seed)

    dataset_paths = resolve_dataset_paths(config.dataset)
    if not dataset_paths:
        raise FileNotFoundError(f"No .txt datasets found under: {config.dataset}")

    logger.info("Resolved %d dataset file(s).", len(dataset_paths))
    for dataset_path in dataset_paths:
        logger.info("Dataset file: %s", dataset_path)

    predictor: CopySourcePredictor | HFPredictor
    if config.dry_run:
        logger.info("Dry-run enabled. Source sentence will be copied as prediction.")
        predictor = CopySourcePredictor()
    else:
        logger.info("Loading model: %s", config.model_name)
        predictor = HFPredictor(
            model_name=config.model_name,
            prompt_prefix=config.prompt_prefix,
            device=config.device,
            torch_dtype=config.torch_dtype,
            max_new_tokens=config.max_new_tokens,
            generation_buffer=config.generation_buffer,
            trust_remote_code=config.trust_remote_code,
            attn_implementation=config.attn_implementation,
        )
        logger.info("Model loaded successfully.")

    reports: list[dict[str, Any]] = []
    all_src: list[str] = []
    all_trg: list[str] = []
    all_prd: list[str] = []

    run_start = time.perf_counter()
    anomaly_writer = AnomalyWriter(anomalies_path)
    try:
        for dataset_path in dataset_paths:
            load_result = load_dataset(dataset_path, logger)
            logger.info(
                "Loaded %d parsed sample(s) from %s (empty=%d malformed=%d).",
                len(load_result.samples),
                dataset_path,
                load_result.empty_lines,
                load_result.malformed_lines,
            )
            report, src_sents, trg_sents, prd_sents = evaluate_one_file(
                load_result=load_result,
                config=config,
                predictor=predictor,
                logger=logger,
                anomaly_writer=anomaly_writer,
            )
            reports.append(report)
            all_src.extend(src_sents)
            all_trg.extend(trg_sents)
            all_prd.extend(prd_sents)
    finally:
        anomaly_writer.close()

    overall = {
        "evaluated_samples": len(all_src),
        "sentence_detect": metric_dict(Metrics.compute_sentence_detect(all_src, all_trg, all_prd)) if all_src else None,
        "sentence_correct": metric_dict(Metrics.compute_sentence_correct(all_src, all_trg, all_prd)) if all_src else None,
        "char_detect": metric_dict(Metrics.compute_char_detect(all_src, all_trg, all_prd)) if all_src else None,
        "char_correct": metric_dict(Metrics.compute_char_correct(all_src, all_trg, all_prd)) if all_src else None,
        "elapsed_seconds": round(time.perf_counter() - run_start, 3),
    }

    summary = {
        "run_id": run_id,
        "timestamp": datetime.now().astimezone().isoformat(),
        "config": {
            **asdict(config),
            "output_dir": str(config.output_dir.resolve()),
            "results_file": str(config.results_file.resolve()),
        },
        "resolved_files": [str(path) for path in dataset_paths],
        "reports": reports,
        "overall": overall,
        "log_file": str(log_path),
        "anomalies_file": str(anomalies_path),
        "summary_json": str(summary_json_path),
    }

    with summary_json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    write_results_text(summary=summary, results_file=config.results_file.resolve())
    logger.info("Evaluation finished in %.3f seconds.", overall["elapsed_seconds"])
    logger.info("Results appended to %s", config.results_file.resolve())
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.max_seq <= 0:
        parser.error("--max_seq must be a positive integer.")
    if args.batch_size <= 0:
        parser.error("--batch_size must be a positive integer.")
    if args.max_new_tokens <= 0:
        parser.error("--max_new_tokens must be a positive integer.")
    if args.generation_buffer < 0:
        parser.error("--generation_buffer must be zero or a positive integer.")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer when provided.")

    config = EvalConfig(
        dataset=args.dataset,
        model_name=args.model_name,
        max_seq=args.max_seq,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        generation_buffer=args.generation_buffer,
        device=args.device,
        torch_dtype=args.torch_dtype,
        prompt_prefix=args.prompt_prefix,
        output_dir=Path(args.output_dir),
        results_file=Path(args.results_file),
        limit=args.limit,
        seed=args.seed,
        dry_run=args.dry_run,
        trust_remote_code=args.trust_remote_code,
        attn_implementation=args.attn_implementation,
        log_level=args.log_level,
    )
    run_evaluation(config)
    return 0

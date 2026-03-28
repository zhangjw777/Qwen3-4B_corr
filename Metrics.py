from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple


class Metrics:

    @staticmethod
    def _calc_prf(tp: int, pred_pos: int, pos: int, fp: int, neg: int) -> Tuple[float, float, float, float]:
        p = 1.0 * tp / (pred_pos + 1e-12)
        r = 1.0 * tp / (pos + 1e-12)
        f1 = 2.0 * (p * r) / (p + r + 1e-12)
        fpr = 1.0 * fp / (neg + 1e-12)
        return p, r, f1, fpr

    @staticmethod
    def _to_units(sentence: Sequence[str] | str) -> List[str]:
        if isinstance(sentence, str):
            return list(sentence)
        return [str(unit) for unit in sentence]

    @staticmethod
    def _to_text(sentence: Sequence[str] | str) -> str:
        if isinstance(sentence, str):
            return sentence
        return "".join([str(unit) for unit in sentence])

    @staticmethod
    def _difference(src: Sequence[str] | str, trg: Sequence[str] | str) -> str:
        src_units = Metrics._to_units(src)
        trg_units = Metrics._to_units(trg)
        diff_units: List[str] = []
        for src_char, trg_char in zip(src_units, trg_units):
            if src_char != trg_char:
                diff_units.append(f"({src_char}->{trg_char})")
            else:
                diff_units.append(src_char)
        return "".join(diff_units)

    @staticmethod
    def _iter_char_triplets(
        src_sents: Sequence[Sequence[str] | str],
        trg_sents: Sequence[Sequence[str] | str],
        prd_sents: Sequence[Sequence[str] | str],
    ) -> Iterable[Tuple[str, str, str]]:
        # 字符级统计按最短长度对齐；评估脚本会在更早阶段过滤异常长度样本。
        for src, trg, prd in zip(src_sents, trg_sents, prd_sents):
            for src_char, trg_char, prd_char in zip(
                Metrics._to_units(src),
                Metrics._to_units(trg),
                Metrics._to_units(prd),
            ):
                yield src_char, trg_char, prd_char

    @staticmethod
    def _sentence_error_positions(src: Sequence[str] | str, trg: Sequence[str] | str) -> Tuple[int, ...]:
        src_units = Metrics._to_units(src)
        trg_units = Metrics._to_units(trg)
        return tuple(idx for idx, (src_char, trg_char) in enumerate(zip(src_units, trg_units)) if src_char != trg_char)

    @staticmethod
    def _build_metric_dict(p: float, r: float, f1: float, fpr: float) -> Dict[str, float]:
        return {
            "p": float(p),
            "r": float(r),
            "f1": float(f1),
            "fpr": float(fpr),
        }

    @staticmethod
    def compute_detect(
        src_sents: Sequence[Sequence[str] | str],
        trg_sents: Sequence[Sequence[str] | str],
        prd_sents: Sequence[Sequence[str] | str],
    ) -> Tuple[float, float, float, float]:
        # 兼容旧接口：句子级宽松检测，只要改了就算检出。
        pos_sents, neg_sents, tp_sents, fp_sents, prd_pos_sents = 0, 0, 0, 0, 0
        for src, trg, prd in zip(src_sents, trg_sents, prd_sents):
            src_text = Metrics._to_text(src)
            trg_text = Metrics._to_text(trg)
            prd_text = Metrics._to_text(prd)

            if src_text != trg_text:
                pos_sents += 1
                if prd_text != src_text:
                    tp_sents += 1
            else:
                neg_sents += 1
                if prd_text != trg_text:
                    fp_sents += 1

            if src_text != prd_text:
                prd_pos_sents += 1

        return Metrics._calc_prf(
            tp=tp_sents,
            pred_pos=prd_pos_sents,
            pos=pos_sents,
            fp=fp_sents,
            neg=neg_sents,
        )

    @staticmethod
    def compute(
        src_sents: Sequence[Sequence[str] | str],
        trg_sents: Sequence[Sequence[str] | str],
        prd_sents: Sequence[Sequence[str] | str],
    ) -> Tuple[float, float, float, float, List[str], List[str], List[str]]:
        # 兼容旧接口：句子级纠正，要求整句改对。
        pos_sents: List[str] = []
        neg_sents: List[str] = []
        tp_sents: List[str] = []
        fp_sents: List[str] = []
        fn_sents: List[str] = []
        prd_pos_sents: List[str] = []

        for src, trg, prd in zip(src_sents, trg_sents, prd_sents):
            src_text = Metrics._to_text(src)
            trg_text = Metrics._to_text(trg)
            prd_text = Metrics._to_text(prd)

            gold_diff = Metrics._difference(src, trg)
            if src_text != trg_text:
                pos_sents.append(gold_diff)
                if prd_text == trg_text:
                    tp_sents.append(gold_diff)
                else:
                    fn_sents.append(gold_diff)
            else:
                neg_sents.append(gold_diff)
                if prd_text != trg_text:
                    fp_sents.append(Metrics._difference(trg, prd))

            if src_text != prd_text:
                prd_pos_sents.append(Metrics._difference(src, prd))

        p, r, f1, fpr = Metrics._calc_prf(
            tp=len(tp_sents),
            pred_pos=len(prd_pos_sents),
            pos=len(pos_sents),
            fp=len(fp_sents),
            neg=len(neg_sents),
        )

        return p, r, f1, fpr, tp_sents, fp_sents, fn_sents

    @staticmethod
    def compute_sentence_detect(
        src_sents: Sequence[Sequence[str] | str],
        trg_sents: Sequence[Sequence[str] | str],
        prd_sents: Sequence[Sequence[str] | str],
    ) -> Tuple[float, float, float, float]:
        # 句子级检测：预测的错误位置集合必须与金标准完全一致。
        pos_sents, neg_sents, tp_sents, fp_sents, prd_pos_sents = 0, 0, 0, 0, 0
        for src, trg, prd in zip(src_sents, trg_sents, prd_sents):
            gold_positions = Metrics._sentence_error_positions(src, trg)
            pred_positions = Metrics._sentence_error_positions(src, prd)

            if gold_positions:
                pos_sents += 1
                if pred_positions == gold_positions:
                    tp_sents += 1
            else:
                neg_sents += 1
                if pred_positions:
                    fp_sents += 1

            if pred_positions:
                prd_pos_sents += 1

        return Metrics._calc_prf(
            tp=tp_sents,
            pred_pos=prd_pos_sents,
            pos=pos_sents,
            fp=fp_sents,
            neg=neg_sents,
        )

    @staticmethod
    def compute_sentence_correct(
        src_sents: Sequence[Sequence[str] | str],
        trg_sents: Sequence[Sequence[str] | str],
        prd_sents: Sequence[Sequence[str] | str],
    ) -> Tuple[float, float, float, float]:
        # 句子级纠正：整句预测必须与金标准完全一致。
        pos_sents, neg_sents, tp_sents, fp_sents, prd_pos_sents = 0, 0, 0, 0, 0
        for src, trg, prd in zip(src_sents, trg_sents, prd_sents):
            src_text = Metrics._to_text(src)
            trg_text = Metrics._to_text(trg)
            prd_text = Metrics._to_text(prd)

            gold_positive = src_text != trg_text
            pred_positive = src_text != prd_text

            if gold_positive:
                pos_sents += 1
                if prd_text == trg_text:
                    tp_sents += 1
            else:
                neg_sents += 1
                if pred_positive:
                    fp_sents += 1

            if pred_positive:
                prd_pos_sents += 1

        return Metrics._calc_prf(
            tp=tp_sents,
            pred_pos=prd_pos_sents,
            pos=pos_sents,
            fp=fp_sents,
            neg=neg_sents,
        )

    @staticmethod
    def compute_sentence_level(
        src_sents: Sequence[Sequence[str] | str],
        trg_sents: Sequence[Sequence[str] | str],
        prd_sents: Sequence[Sequence[str] | str],
    ) -> Dict[str, Dict[str, float]]:
        detect = Metrics.compute_sentence_detect(src_sents, trg_sents, prd_sents)
        correct = Metrics.compute_sentence_correct(src_sents, trg_sents, prd_sents)
        return {
            "detect": Metrics._build_metric_dict(*detect),
            "correct": Metrics._build_metric_dict(*correct),
        }

    @staticmethod
    def compute_char_detect(
        src_sents: Sequence[Sequence[str] | str],
        trg_sents: Sequence[Sequence[str] | str],
        prd_sents: Sequence[Sequence[str] | str],
    ) -> Tuple[float, float, float, float]:
        # 字符级检测：只看是否定位到错误位置，不要求改对。
        pos_chars, neg_chars, tp_chars, fp_chars, prd_pos_chars = 0, 0, 0, 0, 0
        for src_char, trg_char, prd_char in Metrics._iter_char_triplets(src_sents, trg_sents, prd_sents):
            has_error = src_char != trg_char
            changed = src_char != prd_char

            if has_error:
                pos_chars += 1
                if changed:
                    tp_chars += 1
            else:
                neg_chars += 1
                if changed:
                    fp_chars += 1

            if changed:
                prd_pos_chars += 1

        return Metrics._calc_prf(
            tp=tp_chars,
            pred_pos=prd_pos_chars,
            pos=pos_chars,
            fp=fp_chars,
            neg=neg_chars,
        )

    @staticmethod
    def compute_char_correct(
        src_sents: Sequence[Sequence[str] | str],
        trg_sents: Sequence[Sequence[str] | str],
        prd_sents: Sequence[Sequence[str] | str],
    ) -> Tuple[float, float, float, float]:
        # 字符级纠正：位置要找对且字符要改成金标准。
        pos_chars, neg_chars, tp_chars, fp_neg_chars, prd_pos_chars = 0, 0, 0, 0, 0
        for src_char, trg_char, prd_char in Metrics._iter_char_triplets(src_sents, trg_sents, prd_sents):
            has_error = src_char != trg_char
            changed = src_char != prd_char
            corrected = prd_char == trg_char

            if has_error:
                pos_chars += 1
                if corrected:
                    tp_chars += 1
            else:
                neg_chars += 1
                if changed:
                    fp_neg_chars += 1

            if changed:
                prd_pos_chars += 1

        return Metrics._calc_prf(
            tp=tp_chars,
            pred_pos=prd_pos_chars,
            pos=pos_chars,
            fp=fp_neg_chars,
            neg=neg_chars,
        )

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


DEFAULT_MODEL_NAME = "twnlp/ChineseErrorCorrector3-4B"
DEFAULT_PROMPT_PREFIX = (
    "你是一个文本纠错专家，纠正输入句子中的错误，并只输出纠正后的句子，不要解释，不要添加任何前缀，输入句子为："
)


class Predictor(Protocol):
    def predict_batch(self, sources: Sequence[str]) -> list[str]:
        ...


def build_user_prompt(sentence: str, prompt_prefix: str = DEFAULT_PROMPT_PREFIX) -> str:
    return f"{prompt_prefix}{sentence}"


@dataclass
class CopySourcePredictor:
    def predict_batch(self, sources: Sequence[str]) -> list[str]:
        return [str(source) for source in sources]


class HFPredictor:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        prompt_prefix: str = DEFAULT_PROMPT_PREFIX,
        device: str = "auto",
        torch_dtype: str = "auto",
        max_new_tokens: int = 512,
        generation_buffer: int = 16,
        trust_remote_code: bool = False,
        attn_implementation: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Missing required dependencies. Please install requirements.txt before running model inference."
            ) from exc

        self._torch = torch
        self.prompt_prefix = prompt_prefix
        self.max_new_tokens = max_new_tokens
        self.generation_buffer = generation_buffer

        resolved_dtype = self._resolve_torch_dtype(torch_dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        model_kwargs: dict[str, object] = {
            "trust_remote_code": trust_remote_code,
            "torch_dtype": resolved_dtype,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation

        if device == "auto":
            model_kwargs["device_map"] = "auto"
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            self.model.to(device)

        self.model.eval()
        self.input_device = next(self.model.parameters()).device

    def _resolve_torch_dtype(self, torch_dtype: str):
        dtype_name = torch_dtype.lower()
        if dtype_name == "auto":
            return "auto"
        if dtype_name == "bfloat16":
            return self._torch.bfloat16
        if dtype_name == "float16":
            return self._torch.float16
        if dtype_name == "float32":
            return self._torch.float32
        raise ValueError(f"Unsupported torch dtype: {torch_dtype}")

    def _apply_chat_template(self, sentence: str) -> str:
        messages = [{"role": "user", "content": build_user_prompt(sentence, self.prompt_prefix)}]
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                enable_thinking=False,
                **template_kwargs,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, **template_kwargs)

    def predict_batch(self, sources: Sequence[str]) -> list[str]:
        if not sources:
            return []

        prompt_texts = [self._apply_chat_template(sentence) for sentence in sources]
        model_inputs = self.tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
        )
        model_inputs = {name: tensor.to(self.input_device) for name, tensor in model_inputs.items()}
        prompt_lengths = model_inputs["attention_mask"].sum(dim=1).tolist()

        batch_max_source_len = max(len(sentence) for sentence in sources)
        generation_limit = min(
            self.max_new_tokens,
            max(32, batch_max_source_len + self.generation_buffer),
        )

        with self._torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                do_sample=False,
                max_new_tokens=generation_limit,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )

        outputs: list[str] = []
        for index, generated in enumerate(generated_ids):
            prompt_length = int(prompt_lengths[index])
            generated_only = generated[prompt_length:]
            outputs.append(
                self.tokenizer.decode(
                    generated_only,
                    skip_special_tokens=True,
                )
            )
        return outputs

"""Hugging Face wrappers for the VLM under test and the text LLM that extracts claims."""
from __future__ import annotations

import os

from PIL import Image


class TextLLM:
    """Greedy text LLM for claim extraction (and, optionally, judging), kept
    deterministic so its noise is not confused with the VLM's uncertainty."""

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        chat_template_kwargs: dict | None = None,
    ) -> None:
        """chat_template_kwargs go to apply_chat_template, e.g.
        {"enable_thinking": False} for Qwen3.x models, which think by
        default. Vision-language checkpoints (e.g. Qwen/Qwen3.6-27B) are
        loaded with their image-text class and used text-only."""
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Model execution requires torch and transformers. Install the "
                "packages listed in requirements.txt."
            ) from exc
        self.torch = torch
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            model_class = AutoModelForCausalLM
            if getattr(AutoConfig.from_pretrained(model_id), "vision_config", None) is not None:
                from transformers import AutoModelForImageTextToText
                model_class = AutoModelForImageTextToText
            self.model = model_class.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=device,
            )
        except OSError as exc:
            raise RuntimeError(
                f"Could not load '{model_id}'. If this is a gated model, run "
                "`huggingface-cli login` or set HF_TOKEN, and accept the model "
                "license on huggingface.co first."
            ) from exc

    def _prompt(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs
        )

    def generate(self, system: str, user: str, max_new_tokens: int = 400) -> str:
        prompt = self._prompt(system, user)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def generate_batch(self, system: str, users: list[str], max_new_tokens: int = 400) -> list[str]:
        """generate() for several user messages in one padded forward pass.
        Greedy as well; results can differ from one-at-a-time calls only
        through bf16 rounding under padding."""
        if not users:
            return []
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        inputs = self.tokenizer(
            [self._prompt(system, u) for u in users], return_tensors="pt", padding=True
        ).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        start = inputs["input_ids"].shape[1]
        return [self.tokenizer.decode(row[start:], skip_special_tokens=True) for row in output]


VLM_SYSTEM = """You are a careful medical imaging assistant answering questions about a single medical image.

First, briefly explain the relevant visual findings that support your answer. Then end your response with exactly one final sentence that states a single, unambiguous answer - this must be the last sentence you write, with nothing after it.

Match the final sentence to what the question is asking:
- If the question can be answered yes or no, the final sentence must be exactly: "Final answer: Yes." or "Final answer: No."
- If the question asks to name or identify something specific (an organ, a finding, a location, a count, a measurement), the final sentence must be: "Final answer: <the short answer, 1-2 words>."
- For any other question, the final sentence must still start with "Final answer:" followed by your concise answer in one short phrase or sentence.

Do not hedge, qualify, or leave the final answer ambiguous. If you are uncertain, express that uncertainty in your reasoning beforehand, but still commit to your single best answer in the final sentence - never end with phrases like "it could be either" or "further information is needed" in place of a clear answer."""


class VisionLanguageModel:
    """Generic HF chat-style image-text generator.

    Some VLM families require their own model class or input helper. This
    generic implementation works for models exposed through
    AutoModelForCausalLM (or AutoModelForImageTextToText) and an
    AutoProcessor accepting `images=` and `text=`. Adapt only this class if
    the chosen model family uses a different interface.
    """

    def __init__(self, model_id: str, device: str = "auto") -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor
            try:
                from transformers import AutoModelForImageTextToText
            except ImportError:  # older Transformers releases
                AutoModelForImageTextToText = None
        except ImportError as exc:
            raise RuntimeError(
                "Model execution requires torch and transformers. Install the "
                "packages listed in requirements.txt."
            ) from exc
        self.torch = torch
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        try:
            # Optional cap on image size for processors that tokenise images at
            # native resolution (e.g. Qwen2.5-VL); set VLM_MAX_PIXELS to use it.
            processor_kwargs = {}
            if os.environ.get("VLM_MAX_PIXELS"):
                processor_kwargs["max_pixels"] = int(os.environ["VLM_MAX_PIXELS"])
            self.processor = AutoProcessor.from_pretrained(model_id, **processor_kwargs)
            model_cls = AutoModelForImageTextToText or AutoModelForCausalLM
            self.model = model_cls.from_pretrained(
                model_id, torch_dtype=dtype, device_map=device, trust_remote_code=True
            )
        except OSError as exc:
            raise RuntimeError(
                f"Could not load '{model_id}'. If this is a gated model, run "
                "`huggingface-cli login` or set HF_TOKEN, and accept the model "
                "license on huggingface.co first."
            ) from exc

    def sample_batch(
        self,
        image: Image.Image,
        question: str,
        temperature: float,
        max_new_tokens: int,
        k: int,
        seed: int = 0,
    ) -> list[str]:
        """K stochastic answers in one generate() call (num_return_sequences=k),
        with VLM_SYSTEM asking for a short rationale and a final
        "Final answer: ..." sentence. Sampling: temperature, top_p=0.9."""
        self.torch.manual_seed(seed)
        messages = [
            {"role": "system", "content": VLM_SYSTEM},
            {"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": question}
            ]},
        ]
        if hasattr(self.processor, "apply_chat_template"):
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"{VLM_SYSTEM}\n\n{question}"
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k_: v.to(self.model.device) if hasattr(v, "to") else v
                  for k_, v in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                max_new_tokens=max_new_tokens,
                num_return_sequences=k,
            )
        input_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
        return [
            self.processor.decode(sequence[input_len:], skip_special_tokens=True)
            for sequence in output
        ]

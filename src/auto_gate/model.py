import functools
import gc
import json
import os
import threading
from pathlib import Path

from .config import FLASH, MODELS, Settings, home, isolation
from .fit import describe, fit
from .schema import Decision, ScoreRequest, serialize


def local_model_dir():
    """Development override: AUTO_MODEL_DIR points at a local model folder (config, tokenizer, safetensors)."""
    path = os.environ.get("AUTO_MODEL_DIR")
    if path and not (Path(path) / "config.json").is_file():
        raise ValueError("AUTO_MODEL_DIR must contain config.json, the tokenizer and safetensors weights")
    return path or None


def require_published(settings):
    if not settings.revision:
        raise ValueError(
            f"{settings.model} is not published yet. Set AUTO_MODEL_DIR to a local copy to test it."
        )
    return settings.revision


def model_files(settings):
    files = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    bits = MODELS[settings.model].get("bits")
    return files + (
        ["quant_config.json", f"auto_quant_int{bits}.safetensors"] if bits else ["model.safetensors"]
    )


def download(settings: Settings):
    from huggingface_hub import snapshot_download

    if local_model_dir():
        return local_model_dir()
    path = snapshot_download(
        settings.model_id,
        revision=require_published(settings),
        allow_patterns=model_files(settings),
        cache_dir=home() / "models",
    )
    if settings.attention == "flash":
        download_flash_kernel()
    return path


def download_flash_kernel():
    """Fetch the pinned FlashAttention kernel so the runtime can load it offline."""
    import subprocess
    import sys

    # kernels 0.16 sends an invalid (empty) User-Agent when HF_HUB_DISABLE_TELEMETRY is set.
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_DISABLE_TELEMETRY"}
    env["KERNELS_CACHE"] = str(home() / "kernels")
    repo, revision = FLASH.split("@")
    code = "import sys; from kernels import install_kernel; install_kernel(sys.argv[1], revision=sys.argv[2])"
    subprocess.run(
        [sys.executable, *isolation(), "-c", code, repo, revision], check=True, env=env, cwd=home()
    )


def flash_kernel_path():
    """The pinned kernel snapshot written by `download_flash_kernel` (Hugging Face cache layout)."""
    repo, revision = FLASH.split("@")
    return home() / "kernels" / ("kernels--" + repo.replace("/", "--")) / "snapshots" / revision


class Classifier:
    def __init__(self, settings: Settings):
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        # Inference never touches the network: weights and any optional kernel were fetched by `auto download`.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        from .attention import bound_mlp_memory, chunked_attention

        self.settings = settings
        self.lock = threading.Lock()
        self.fallback = None
        self.device = settings.device
        if self.device == "auto":
            self.device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device, self.fallback = "cpu", "CUDA/ROCm unavailable; using CPU"
        if self.device == "mps" and not torch.backends.mps.is_available():
            self.device, self.fallback = "cpu", "MPS unavailable; using CPU"
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        self.path = local_model_dir() or snapshot_download(
            settings.model_id,
            revision=require_published(settings),
            allow_patterns=model_files(settings),
            cache_dir=home() / "models",
            local_files_only=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False
        )
        # ModernBERT encoders (auto-0.4b, auto-150m) use Auto's bounded bidirectional attention. Decoder
        # classifiers (auto-3b, SmolLM3) use PyTorch's fused causal attention and read the last token.
        config = json.loads((Path(self.path) / "config.json").read_text(encoding="utf-8"))
        self.decoder = config.get("model_type") != "modernbert"
        ALL_ATTENTION_FUNCTIONS.register("auto_chunked", chunked_attention)
        self.attention = "sdpa" if self.decoder else "chunked"
        if (
            settings.attention == "flash"
            and self.device == "cuda"
            and not torch.version.hip
            and not self.decoder
        ):
            kernel = flash_kernel_path()
            if kernel.is_dir():
                # kernels 0.16 cannot resolve a single-variant cached snapshot offline (huggingface_hub reports it
                # incomplete), so point it at the pinned local copy instead.
                repo = FLASH.split("@")[0]
                overrides = os.environ.get("LOCAL_KERNELS", "")
                if repo + "=" not in overrides:
                    os.environ["LOCAL_KERNELS"] = ":".join(filter(None, [overrides, f"{repo}={kernel}"]))
                self.attention = "flash"
            else:
                self.fallback = (
                    "FlashAttention kernel not downloaded (run `auto download`); using chunked attention"
                )
        dtype = (
            torch.bfloat16
            if self.device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float32
        )
        if self.decoder:
            # A 3B model in FP32 would need 12 GB; BF16 halves that on every backend (FP16 on pre-Ampere CUDA).
            cuda_bf16 = self.device != "cuda" or torch.cuda.is_bf16_supported(including_emulation=False)
            dtype = torch.bfloat16 if cuda_bf16 else torch.float16
        plan = [(self.device, self.attention, dtype)]
        if self.attention == "flash":
            plan.append((self.device, "chunked", dtype))
        if self.device != "cpu":
            plan.append(
                (
                    "cpu",
                    self.attention if self.decoder else "chunked",
                    torch.bfloat16 if self.decoder else torch.float32,
                )
            )
        warmup = (
            self.tokenizer("Auto warm-up", return_tensors="pt")["input_ids"]
            if self.decoder
            else torch.tensor([[self.tokenizer.cls_token_id, self.tokenizer.sep_token_id]])
        )
        for step, (device, attention, dtype) in enumerate(plan):
            try:
                implementation = {"flash": FLASH, "sdpa": "sdpa"}.get(attention, "auto_chunked")
                kernel_options = {"allow_all_kernels": True} if attention == "flash" else {}
                bits = MODELS[settings.model].get("bits")
                if bits:
                    from .quantization import load_quantized

                    self.model = load_quantized(
                        self.path,
                        bits=bits,
                        device=device,
                        dtype=dtype,
                        attn_implementation=implementation,
                        **kernel_options,
                    )
                else:
                    self.model = (
                        AutoModelForSequenceClassification.from_pretrained(
                            self.path,
                            dtype=dtype,
                            local_files_only=True,
                            trust_remote_code=False,
                            attn_implementation=implementation,
                            **kernel_options,
                        )
                        .to(device)
                        .eval()
                    )
                self.device, self.attention = device, attention
                # A tiny forward pass surfaces kernel and backend failures now instead of on the first request.
                with torch.inference_mode():
                    self._forward(warmup.to(device))
                break
            except (RuntimeError, ImportError, ValueError, KeyError, OSError, NotImplementedError) as error:
                if step == len(plan) - 1:
                    raise
                self.model = None
                gc.collect()
                following = plan[step + 1]
                self.fallback = (
                    f"{attention} attention on {device} failed to initialize ({type(error).__name__}); "
                    f"using {following[1]} attention on {following[0]}"
                )
        if self.model.config.id2label != {0: "approve", 1: "deny"}:
            raise ValueError("Unexpected model label mapping")
        # Exact; keeps the per-token MLP from materializing full-length intermediates on long inputs.
        bound_mlp_memory(self.model)

    @property
    def fit_budget(self):
        """Target size for long sessions. Global attention makes long inputs slow off-GPU (32k tokens: ~10 s on
        Apple MPS, ~37 s on CPU with auto-0.4b-2), and the hook runs before every tool call."""
        automatic = 32768 if self.device == "cuda" else 8192
        return min(self.settings.max_tokens, self.settings.fit_tokens or automatic)

    def info(self):
        import torch

        return {
            "device": self.device,
            "backend": "rocm" if self.device == "cuda" and torch.version.hip else self.device,
            "attention": self.attention,
            "dtype": str(next(self.model.parameters()).dtype),
            "quantization": f"int{MODELS[self.settings.model]['bits']}"
            if "bits" in MODELS[self.settings.model]
            else None,
            "max_tokens": self.settings.max_tokens,
            "fit_tokens": self.fit_budget if self.settings.fit_context else None,
            "model": f"local:{self.path}" if local_model_dir() else self.settings.model_id,
            "revision": None if local_model_dir() else self.settings.revision,
            "architecture": "decoder" if self.decoder else "modernbert",
            "fallback": self.fallback,
        }

    def _forward(self, ids):
        from .attention import forward_classifier

        if self.decoder:
            return self.model(input_ids=ids).logits
        if self.attention == "chunked":
            return forward_classifier(self.model, ids)
        return self.model(input_ids=ids).logits

    def score(self, request: ScoreRequest) -> Decision:
        import torch

        if not request.context_complete or not request.user_text.strip():
            return Decision(decision="review", reason="User context is incomplete; host review required")
        ids = self.tokenizer(serialize(request), return_tensors="pt", truncation=False)["input_ids"]
        count, trimmed = ids.shape[-1], None
        if count > self.fit_budget and self.settings.fit_context:
            request, trimmed, ids = self._fit(request)
            if request is None:
                return Decision(
                    decision="review",
                    tokens=count,
                    reason="The proposed call, the user's first and latest messages and the newest action exceed "
                    f"the {self.fit_budget}-token context budget",
                )
            count = ids.shape[-1]
        if count > self.settings.max_tokens:
            return Decision(
                decision="review",
                tokens=count,
                reason=f"Context exceeds the {self.settings.max_tokens}-token runtime budget; no text was dropped",
            )
        # Queue size is constrained by the HTTP layer; one model evaluation per process.
        with self.lock, torch.inference_mode():
            try:
                logits = self._forward(ids.to(self.device))
            except (RuntimeError, NotImplementedError):
                if self.device == "cpu":
                    return Decision(decision="review", reason="Inference failed; host review required")
                self.model = self.model.to("cpu", dtype=torch.float32)
                if not self.decoder:
                    self.device, self.attention = "cpu", "chunked"
                    self.model.set_attn_implementation("auto_chunked")
                else:
                    self.device = "cpu"
                self.fallback = "GPU inference failed; using CPU"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                try:
                    logits = self._forward(ids)
                except (RuntimeError, NotImplementedError):
                    return Decision(decision="review", reason="Inference failed; host review required")
            if not torch.isfinite(logits).all():
                return Decision(decision="review", reason="Non-finite model output; host review required")
            probability = logits.detach().cpu().double().softmax(-1)[0, 1].item()
            if self.device == "mps" and count > 4096:
                # Return long-request buffers to the system instead of keeping them in MPS's cache.
                torch.mps.empty_cache()
        verdict = "deny" if probability >= self.settings.threshold else "approve"
        return Decision(
            decision=verdict,
            p_deny=probability,
            reason=f"Auto: {verdict} (P(deny)={probability:.4f}{describe(trimmed)})",
            tokens=count,
            device=self.device,
            model=self.settings.model_id,
            revision=self.settings.revision,
            trimmed=trimmed,
        )

    def _fit(self, request):
        """Exact token pass of fit.py's policy. Returns (request, trimmed, ids) or (None, None, None)."""

        @functools.cache  # each retry below measures mostly the same text
        def tokens(value):
            return len(self.tokenizer(value, add_special_tokens=False)["input_ids"])

        payload = request.model_dump()
        limit = self.fit_budget
        base = tokens(serialize(ScoreRequest(**{**payload, "user_request": "-", "history": []}))) + 2
        budget = limit
        for attempt in range(6):
            fitted, trimmed = fit(payload, tokens, budget, base)
            if fitted is None:
                break
            fitted = ScoreRequest(**fitted)
            ids = self.tokenizer(serialize(fitted), return_tensors="pt", truncation=False)["input_ids"]
            if ids.shape[-1] <= limit:
                return fitted, trimmed, ids
            # Piecewise counts drift at piece boundaries; shrink by the overflow plus a growing margin and retry.
            budget = (
                min(int(budget * limit / ids.shape[-1]), budget - (ids.shape[-1] - limit)) - 32 * 2**attempt
            )
        return None, None, None

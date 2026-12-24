import functools
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from platformdirs import user_data_path

# Pinned, verified models. Upgrade Auto to change a pin.
MODELS = {
    "auto-0.4b-3": {
        "id": "ProCreations/auto-0.4b-3",
        "revision": "145436d5eb2bbc5d953b1d87cd141fd3f4c6e603",
        "parameters": "395.8M",
        "download": "about 0.8 GB",
    },
    "auto-150m-3": {
        "id": "ProCreations/auto-150m-3",
        "revision": "fc5e36b8518cfafd323017ce2f1f99d6940ef75d",
        "parameters": "149.6M",
        "download": "about 0.3 GB",
    },
    "auto-0.4b-2": {
        "id": "ProCreations/auto-0.4b-2",
        "revision": "456e153dad2b12db14babb1dbdc8f8ece607e80a",
        "parameters": "395.8M",
        "download": "about 0.8 GB",
    },
    "auto-200m-2": {
        "id": "ProCreations/auto-200m-2",
        "revision": "0bbb929f07564a22f6bd67d6624467bca6f1ab14",
        "parameters": "149.6M",
        "download": "about 0.3 GB",
    },
    # Decoder classifier (SmolLM3). Needs a GPU in practice: BF16 weights, about 6.2 GB of memory.
    "auto-3b-3": {
        "id": "ProCreations/auto-3b-3",
        "revision": "ffc6e7b0074c842d07907ec126ee99c493c37cf9",
        "parameters": "3.08B",
        "download": "about 6.2 GB",
    },
    "auto-200m-2-int4": {
        "id": "ProCreations/auto-200m-2-int4",
        "revision": "b907c818cb83fdc5b8c1343ed66db0b155c1e7fb",
        "parameters": "149.6M",
        "download": "about 77 MB",
        "bits": 4,
    },
    "auto-200m-2-int8": {
        "id": "ProCreations/auto-200m-2-int8",
        "revision": "2501a22901e8cc520c746a86f3f9d04f7feaaefb",
        "parameters": "149.6M",
        "download": "about 150 MB",
        "bits": 8,
    },
}
DEFAULT_MODEL = "auto-0.4b-3"
MODEL_ID = MODELS[DEFAULT_MODEL]["id"]
MODEL_REVISION = MODELS[DEFAULT_MODEL]["revision"]
FLASH = "kernels-community/flash-attn2@81fb77c12b2ad5d69380669b46739d5868614502"


def home() -> Path:
    path = Path(os.environ.get("AUTO_HOME") or user_data_path("auto", "SSHDotCodes"))
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


@functools.cache
def isolation():
    """Interpreter options that keep the current folder off Python's import path.

    Agents start Auto inside a project. Without this, `python -m auto_gate` imports a json.py from that project before
    the real one, so the project could answer in Auto's place. `-I` also ignores packages installed with
    `pip install --user`; for those, `-E -P` (Python 3.11) leaves out only the current folder and PYTHONPATH."""
    for flags in [("-I",), ("-E", "-P")] if sys.version_info >= (3, 11) else [("-I",)]:
        check = [sys.executable, *flags, "-c", "import auto_gate"]
        if subprocess.run(check, cwd=home(), capture_output=True).returncode == 0:
            return flags
    raise ValueError(
        "Python cannot find Auto without the current folder or PYTHONPATH, so a project could replace it. "
        "Install Auto in an environment of its own, then run `auto install` again."
    )


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w", encoding="utf-8") as stream:
        if os.name != "nt":
            os.chmod(temp, 0o600)
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    os.replace(temp, path)


@dataclass
class Settings:
    device: str = "auto"
    attention: str = "chunked"
    max_tokens: int = 32768
    threshold: float = 0.5
    timeout: float = 120.0
    model: str = DEFAULT_MODEL
    # Over-budget sessions: trim the oldest context to fit (fit.py) instead of returning review, down to
    # `fit_tokens`; 0 picks a size that stays fast per tool call on the active device (see Classifier.fit_budget).
    fit_context: bool = True
    fit_tokens: int = 0

    @property
    def model_id(self) -> str:
        return MODELS[self.model]["id"]

    @property
    def revision(self) -> str:
        return MODELS[self.model]["revision"]

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError("model must be one of: " + ", ".join(MODELS))
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("device must be auto, cpu, cuda, or mps (ROCm uses cuda)")
        if self.attention not in {"chunked", "flash"}:
            raise ValueError("attention must be chunked or flash")
        if not 128 <= self.max_tokens <= 65536:
            raise ValueError("max_tokens must be between 128 and 65536")
        if not isinstance(self.fit_context, bool):
            raise ValueError("fit_context must be true or false")
        if self.fit_tokens and not 512 <= self.fit_tokens <= 65536:
            raise ValueError("fit_tokens must be 0 (automatic) or between 512 and 65536")
        if not 0 < self.threshold < 1 or not 1 <= self.timeout <= 600:
            raise ValueError("threshold must be in (0,1); timeout must be 1–600 seconds")

    def save(self):
        write_json(home() / "config.json", asdict(self))

    @classmethod
    def load(cls):
        path = home() / "config.json"
        if not path.exists():
            return cls()
        values = json.loads(path.read_text(encoding="utf-8"))
        # v0.1.0 stored the pinned repository and revision; map them to the model name. Its saved 8,192-token
        # default was a memory precaution that the bounded attention path no longer needs.
        model_id = values.pop("model_id", None)
        values.pop("revision", None)
        if "model" not in values and model_id:
            values["model"] = next((name for name, m in MODELS.items() if m["id"] == model_id), model_id)
            if values.get("max_tokens") == 8192:
                values["max_tokens"] = cls.max_tokens
        return cls(**values)

"""Exercise the installed engine-local dependencies without network or model downloads."""

import argparse
import platform

import torch
from safetensors.torch import load, save
from tokenizers import Tokenizer
from tokenizers.models import WordLevel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    device = parser.parse_args().device
    codec = Tokenizer(WordLevel({"ok": 0}))
    if codec.encode("ok").ids != [0]:
        raise RuntimeError("Tokenizer smoke test failed")
    x = torch.arange(4, dtype=torch.float32, device=device).reshape(2, 2)
    saved = save({"matrix": (x @ x.T).cpu()})
    torch.testing.assert_close(load(saved)["matrix"], torch.tensor([[1.0, 3.0], [3.0, 13.0]]))
    print(f"Passed on {device}, Python {platform.python_version()}, PyTorch {torch.__version__}")


if __name__ == "__main__":
    main()

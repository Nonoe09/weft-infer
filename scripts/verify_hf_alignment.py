#!/usr/bin/env python3
"""Cross-check C++20 BpeTokenizer / udf-run output against HuggingFace AutoTokenizer.

Usage:
    python3 scripts/verify_hf_alignment.py --model /path/to/Qwen2.5-or-Qwen3-HF-dir \
        [--udf-run ./build/udf-run]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local HuggingFace model directory")
    parser.add_argument("--udf-run", default="./build/udf-run", help="Path to udf-run binary")
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("ERROR: transformers is not installed. Run: pip install transformers", file=sys.stderr)
        return 1

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    samples = [
        "Hello, world! Let's test contractions: I'm don't we're you've they'll she'd.",
        "    def fibonacci(n: int = 10) -> int:\n        return n if n <= 1 else fibonacci(n - 1) + fibonacci(n - 2)",
        "你好，世界！2026年消费级本地推理 🚀✨ Mixed中文English_123.",
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n写一段快排代码<|im_end|>\n<|im_start|>assistant\n",
    ]

    print(f"Loaded AutoTokenizer from {args.model} (vocab_size={len(tok)})")
    has_cpp = Path(args.udf_run).exists()
    for idx, text in enumerate(samples):
        hf_ids = tok.encode(text, add_special_tokens=False)
        decoded = tok.decode(hf_ids, skip_special_tokens=False)
        assert decoded == text, f"HF roundtrip mismatch on sample {idx}"

        if has_cpp:
            res = subprocess.run(
                [args.udf_run, "--model", args.model, "--prompt", text, "--tokenize-only"],
                capture_output=True, text=True, check=True
            )
            cpp_ids = json.loads(res.stdout)["ids"]
            if cpp_ids != hf_ids:
                print(f"[MISMATCH Sample {idx}]\n  HF : {hf_ids}\n  C++: {cpp_ids}", file=sys.stderr)
                return 1
            print(f"[MATCH Sample {idx}] {len(hf_ids)} tokens 100% aligned with AutoTokenizer")
        else:
            print(f"[HF Sample {idx}] len={len(hf_ids)} ids[:12]={hf_ids[:12]}")

    # Verify AutoAWQ / AutoGPTQ config metadata if present
    cfg_path = Path(args.model) / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        print("Model config summary:", {
            "model_type": cfg.get("model_type"),
            "hidden_size": cfg.get("hidden_size"),
            "num_hidden_layers": cfg.get("num_hidden_layers"),
            "head_dim": cfg.get("head_dim"),
            "tie_word_embeddings": cfg.get("tie_word_embeddings"),
            "quantization_config": cfg.get("quantization_config"),
        })

    if Path(args.udf_run).exists():
        print(f"\nRunning smoke decode via {args.udf_run}...")
        cmd = [
            args.udf_run,
            "--model", args.model,
            "--chat",
            "--prompt", samples[2],
            "--max-tokens", "16",
            "--temp", "0",
        ]
        subprocess.run(cmd, check=True)
    else:
        print(f"\nNote: {args.udf_run} not found; skipped live C++ CLI smoke invocation.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

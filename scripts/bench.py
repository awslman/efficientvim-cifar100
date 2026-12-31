"""效率基准：参数量、FLOPs、延迟、吞吐、显存峰值。

用法：
    python scripts/bench.py --config configs/cifar100_efficientvim_m1.yaml
        --out results/tables/bench_evim.json
"""

import argparse
import json
from pathlib import Path

import torch

from evim.config import load_config
from evim.efficiency import (
    count_flops,
    count_params,
    measure_latency,
    peak_memory,
)
from evim.models import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {}
    if "stem_strides" in config:
        kwargs["stem_strides"] = tuple(config["stem_strides"])
    if "width" in config:
        kwargs["width"] = config["width"]
    model = build_model(
        config["model"], num_classes=int(config["num_classes"]), **kwargs
    )
    if config.get("ablate_hsm"):
        from evim.models.ablation import replace_hsm

        replace_hsm(model)
    model = model.to(device)
    size = int(config.get("input_size", 32))

    result = {
        "model": config["model"],
        "params_M": round(count_params(model) / 1e6, 2),
        "flops_M": round(count_flops(model, size, device) / 1e6, 1),
        "input_size": size,
        "latency": [],
        "peak_mem_MiB": {},
    }
    for batch in (1, 8, 32, 128):
        for amp in (False, True):
            result["latency"].append(
                measure_latency(
                    model, size, batch, args.warmup, args.iters, device, amp
                )
            )
        result["peak_mem_MiB"][str(batch)] = peak_memory(
            model, size, batch, device
        )

    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

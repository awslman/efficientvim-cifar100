"""对全部配置跑效率基准，输出 results/tables/bench_all.json。"""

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
from evim.models.ablation import replace_hsm

CONFIGS = [
    ("resnet18", "configs/cifar100_resnet18.yaml"),
    ("resnet18_w65", "configs/cifar100_resnet18_w65.yaml"),
    ("evim_m1", "configs/cifar100_efficientvim_m1.yaml"),
    ("evim_m1_ablate_hsm", "configs/cifar100_evim_ablate_hsm.yaml"),
    ("mobilenetv3", "configs/cifar100_mobilenetv3.yaml"),
    ("mobilenetv3_large", "configs/cifar100_mobilenetv3_large.yaml"),
]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for name, config_path in CONFIGS:
        config = load_config(config_path)
        kwargs = {}
        if "stem_strides" in config:
            kwargs["stem_strides"] = tuple(config["stem_strides"])
        if "width" in config:
            kwargs["width"] = config["width"]
        model = build_model(
            config["model"], num_classes=int(config["num_classes"]), **kwargs
        )
        if config.get("ablate_hsm"):
            replace_hsm(model)
        model = model.to(device)
        entry = {
            "params_M": round(count_params(model) / 1e6, 2),
            "flops_M": round(count_flops(model, 32, device) / 1e6, 1),
            "latency": [],
            "peak_mem_MiB": {},
        }
        for batch in (1, 8, 32, 128):
            for amp in (False, True):
                entry["latency"].append(
                    measure_latency(model, 32, batch, 100, 100, device, amp)
                )
            entry["peak_mem_MiB"][str(batch)] = peak_memory(
                model, 32, batch, device
            )
        results[name] = entry
        print(
            json.dumps({"model": name, **entry}, ensure_ascii=False),
            flush=True,
        )

    out = Path("results/tables/bench_all.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("saved", out)


if __name__ == "__main__":
    main()

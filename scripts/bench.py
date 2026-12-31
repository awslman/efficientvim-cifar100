"""效率基准统一脚本（替代原 bench.py / run_bench.py 双实现）。

用法：
    python scripts/bench.py --all --iters 300 --load-best
        --runs-root results/runs_v2
    python scripts/bench.py --config configs/cifar100_efficientvim_m1.yaml
"""

from evim.bench import main

if __name__ == "__main__":
    main()

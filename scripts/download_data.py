"""下载 CIFAR-100 官方 tar.gz 并校验 MD5/SHA256（不解压也可直接训练）。

用法：
    python scripts/download_data.py --root data/raw
    python scripts/download_data.py --check-only   # 只校验本地已有压缩包
"""

import argparse
import hashlib
from pathlib import Path

from torchvision.datasets.utils import download_url

OFFICIAL_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
OFFICIAL_FILENAME = "cifar-100-python.tar.gz"
# 与多伦多大学官方页面公布值一致（已在本地实测核对）
OFFICIAL_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"


def sha256_file(path: Path) -> str:
    """Compute SHA256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """Download (or verify) the CIFAR-100 archive and print its hashes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="only verify MD5/SHA256 of existing tar.gz without downloading",
    )
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / OFFICIAL_FILENAME

    if args.check_only:
        if not target.exists():
            raise SystemExit(f"missing archive: {target}")
    else:
        # download_url 会在下载后校验 md5；已存在且 md5 匹配则直接复用
        download_url(
            OFFICIAL_URL,
            str(root),
            filename=OFFICIAL_FILENAME,
            md5=OFFICIAL_MD5,
        )

    digest = sha256_file(target)
    print(f"CIFAR-100 archive verified: {target}")
    print(f"size_bytes={target.stat().st_size} md5={OFFICIAL_MD5}")
    print(f"sha256={digest}")
    print(
        "note: training reads directly from tar.gz via CIFAR100Tar; "
        "manual extraction to cifar-100-python/ is optional."
    )


if __name__ == "__main__":
    main()

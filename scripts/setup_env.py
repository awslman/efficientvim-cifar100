"""从本机 pip 缓存还原离线环境到 .venv（适用于慢网络）。

先创建虚拟环境：
    D:\\anaconda3\\python.exe -m venv .venv
再运行：
    .venv\\Scripts\\python.exe scripts\\setup_env.py
"""

import os
import sys
import zipfile
from pathlib import Path

TARGET = Path(".venv/Lib/site-packages")
CACHE = Path(os.path.expandvars(r"%LOCALAPPDATA%\pip\cache"))
WANT = {
    ("torch", "2.7.1+cu118"),
    ("torchvision", "0.22.1+cu118"),
    ("numpy", "2.3.2"),
}


def scan():
    found = {}
    for path in CACHE.rglob("*.body"):
        try:
            with zipfile.ZipFile(path) as archive:
                metas = [
                    name
                    for name in archive.namelist()
                    if name.endswith(".dist-info/METADATA")
                ]
                if not metas:
                    continue
                text = archive.read(metas[0]).decode("utf-8", "replace")
                pkg = ver = ""
                for line in text.splitlines()[:20]:
                    if line.startswith("Name:"):
                        pkg = line.split(":", 1)[1].strip()
                    elif line.startswith("Version:"):
                        ver = line.split(":", 1)[1].strip()
                if (pkg, ver) in WANT:
                    found[(pkg, ver)] = path
        except zipfile.BadZipFile:
            continue
    return found


def main():
    if not TARGET.exists():
        print(f"虚拟环境不存在：{TARGET}，请先运行 python -m venv .venv")
        return 1
    found = scan()
    missing = WANT - set(found)
    if missing:
        print(f"缓存中缺少：{sorted(missing)}")
        return 1
    for (pkg, ver), src in found.items():
        print(f"解压 {pkg}=={ver}")
        with zipfile.ZipFile(src) as archive:
            archive.extractall(TARGET)
    # timm 为纯 Python wheel，若本地 wheels 目录仍存在则一并解压
    timm = Path("wheels/timm-1.0.9-py3-none-any.whl")
    if timm.exists():
        print("解压 timm")
        with zipfile.ZipFile(timm) as archive:
            archive.extractall(TARGET)
    print("环境还原完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())

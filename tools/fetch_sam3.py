#!/usr/bin/env python3
"""Fetch the V60 SAM3 checkpoint using only the Python standard library."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.request
from urllib.parse import urlparse

MODELS = Path(__file__).resolve().parents[1] / "models"


def verify(path, metadata):
    if path.stat().st_size != metadata["size_bytes"]:
        raise ValueError(f"{path.name} 大小不符，请检查文件。")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != metadata["sha256"]:
        raise ValueError(f"{path.name} SHA-256 校验失败。请移走此文件后重新下载。")


def fetch(directory=MODELS):
    meta = json.loads((directory / "sam3.provenance.json").read_text(encoding="utf-8"))
    dst = directory / "sam3.pt"
    part = directory / "sam3.pt.part"
    size = meta["size_bytes"]
    url = f"{meta['source']}/resolve/{meta['revision']}/sam3.pt"
    if dst.is_file():
        verify(dst, meta)
        print("已有 models/sam3.pt，SHA-256 通过。")
        return
    print("模型来自 ModelScope 的 facebook/sam3。使用前请阅读 models/SAM-LICENSE.txt。")
    with part.open("a+b") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise RuntimeError("另一个下载任务正在进行。") from err
        if dst.exists():
            raise FileExistsError("目标文件已经存在，请重新运行以校验。")
        start = f.seek(0, os.SEEK_END)
        if start > size:
            raise ValueError("临时文件过大，请移走 models/sam3.pt.part 后重试。")
        if start < size:
            req = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
            if start:
                req.add_header("Range", f"bytes={start}-")
            with urllib.request.urlopen(req, timeout=90) as response:
                if urlparse(response.geturl()).scheme != "https":
                    raise RuntimeError("下载地址必须使用 HTTPS。")
                if response.status == 206:
                    if response.headers.get("Content-Range") != f"bytes {start}-{size-1}/{size}":
                        raise ValueError("服务端返回的分段与预期不符，已保留原进度。")
                elif response.status == 200:
                    start = 0
                else:
                    raise RuntimeError(f"下载请求失败，HTTP {response.status}")
                length = response.headers.get("Content-Length")
                if length and int(length) != size - start:
                    raise ValueError("下载长度不匹配，已保留原进度。")
                if shutil.disk_usage(directory).free < size - f.tell():
                    raise OSError("磁盘空间不足。")
                if not start:
                    f.truncate(0)
                    f.seek(0)
                while block := response.read(4 * 1024 * 1024):
                    if f.tell() + len(block) > size:
                        raise ValueError("文件超过预期大小，停止下载。")
                    f.write(block)
                    print(f"\r已下载 {f.tell()/size:.1%}", end="", flush=True)
                print()
        f.flush()
        if f.tell() < size:
            raise RuntimeError("下载中断，重新运行同一命令可续传。")
        verify(part, meta)
        # Publish only complete, verified files. Never replace an existing model.
        os.link(part, dst)
        part.unlink()
    print("已保存 models/sam3.pt，SHA-256 通过。")


if __name__ == "__main__":
    try:
        fetch()
    except KeyboardInterrupt:
        sys.exit("\n下载已暂停。重新运行同一命令可续传。")
    except (OSError, ValueError, RuntimeError) as err:
        sys.exit(f"\n未完成下载。{err}")

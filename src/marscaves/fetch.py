"""Download helpers: one stream at a time, resumable, size-checked."""
import time
import zipfile
from pathlib import Path

import requests

UA = {"User-Agent": "mars-cave-search/0.1 (research script)"}


def remote_size(url):
    last = None
    for attempt in range(6):
        try:
            r = requests.head(url, headers=UA, timeout=180, allow_redirects=True)
            r.raise_for_status()
            return int(r.headers["Content-Length"])
        except requests.RequestException as e:
            last = e
            print(f"  size check retry {attempt + 1}: {e}", flush=True)
            time.sleep(30)
    raise last


def download(url, dest: Path, check=None, check_every=64 << 20):
    """Resumable download to dest (via dest.part). check() is called every check_every bytes and may raise."""
    size = remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        return size, 0.0
    part = dest.with_name(dest.name + ".part")
    t0 = time.time()
    since = 0
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        headers = dict(UA, Range=f"bytes={have}-")
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code not in (200, 206):
                    raise IOError(f"HTTP {r.status_code}")
                mode = "ab" if r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(chunk_size=4 << 20):
                        f.write(chunk)
                        since += len(chunk)
                        if check and since >= check_every:
                            since = 0
                            check()
        except (requests.RequestException, IOError) as e:
            print(f"  retry {attempt + 1}: {e}", flush=True)
            time.sleep(15)
    if part.stat().st_size != size:
        raise IOError(f"{dest.name}: got {part.stat().st_size} of {size} bytes")
    part.rename(dest)
    return size, time.time() - t0


def extract(zpath: Path, out_dir: Path, skip_ext=(".pdf",)):
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.endswith("/") or n.lower().endswith(skip_ext):
                continue
            out = out_dir / Path(n).name
            if out.exists() and out.stat().st_size == z.getinfo(n).file_size:
                continue
            part = out.with_name(out.name + ".part")
            with z.open(n) as src, open(part, "wb") as dst:
                while True:
                    buf = src.read(16 << 20)
                    if not buf:
                        break
                    dst.write(buf)
            part.rename(out)

from pathlib import Path
import json, hashlib, datetime, urllib.request, shutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows),
        encoding="utf-8",
    )


def rows(path):
    return [
        json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x
    ]


def download(url, path, expected=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or (expected and sha(p) != expected):
        if shutil.disk_usage(ROOT).free < 25 * 2**30:
            raise RuntimeError("D disk below 25 GiB floor")
        temp = p.with_suffix(p.suffix + ".part")
        req = urllib.request.Request(
            url, headers={"User-Agent": "ExperimentResearch/1.0"}
        )
        with urllib.request.urlopen(req, timeout=90) as r, open(temp, "wb") as f:
            expected_size = int(r.headers.get("Content-Length", 0))
            total = 0
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                f.flush()
                total += len(chunk)
                if total % (16 * 1024 * 1024) == 0:
                    print(p.name, total, "bytes", flush=True)
        if expected_size and total != expected_size:
            raise IOError(f"Truncated download: {url}: {total}/{expected_size} bytes")
        if expected and sha(temp) != expected:
            raise ValueError(f"SHA mismatch: {url}")
        temp.replace(p)
    info = {
        "url": url,
        "path": str(p.relative_to(ROOT)),
        "sha256": sha(p),
        "bytes": p.stat().st_size,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    write_json(str(p) + ".manifest.json", info)
    return info


def ranged_download(url, path, size, expected, workers=16):
    import concurrent.futures

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == size and sha(path) == expected:
        return
    folder = path.parent / (path.name + ".ranges")
    folder.mkdir(exist_ok=True)
    chunk = 4 * 1024 * 1024
    n = (size + chunk - 1) // chunk

    def part(i):
        start = i * chunk
        end = min(size, start + chunk) - 1
        p = folder / f"{i:05d}"
        if p.exists() and p.stat().st_size == end - start + 1:
            return
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url + ("&" if "?" in url else "?") + f"part={i}",
                    headers={"Range": f"bytes={start}-{end}"},
                )
                with urllib.request.urlopen(req, timeout=60) as r:
                    assert r.status == 206 and r.headers["Content-Range"].startswith(
                        f"bytes {start}-{end}/"
                    ), (r.status, r.headers)
                    with open(p.with_suffix(".part"), "wb") as f:
                        while True:
                            b = r.read(1024 * 1024)
                            if not b:
                                break
                            f.write(b)
                assert p.with_suffix(".part").stat().st_size == end - start + 1
                p.with_suffix(".part").replace(p)
                return
            except Exception:
                if attempt == 3:
                    raise

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for count, _ in enumerate(ex.map(part, range(n))):
            if count % 16 == 0:
                print(path.name, "verified range", count + 1, "/", n, flush=True)
    temp = path.with_suffix(path.suffix + ".verified_part")
    with open(temp, "wb") as out:
        for i in range(n):
            with open(folder / f"{i:05d}", "rb") as f:
                shutil.copyfileobj(f, out)
    assert temp.stat().st_size == size and sha(temp) == expected, "LFS hash mismatch"
    temp.replace(path)
    write_json(
        str(path) + ".manifest.json",
        {"url": url, "bytes": size, "sha256": expected, "range_verified": True},
    )

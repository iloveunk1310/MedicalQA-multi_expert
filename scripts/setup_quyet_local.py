"""Download and prepare local Quyet-1.0-Medium GGUF + llama-server (+ optional cloudflared) on Drive D:.

Usage:
    python scripts/setup_quyet_local.py --dry-run
    python scripts/setup_quyet_local.py
    python scripts/setup_quyet_local.py --with-cloudflared
    python scripts/setup_quyet_local.py --cuda --model-dir D:/models/quyet --llama-dir D:/tools/llama-cpp
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile

MODEL_REPO = "mradermacher/Quyet-1.0-Medium-GGUF"
MODEL_FILENAME = "Quyet-1.0-Medium.Q4_K_M.gguf"
MODEL_APPROX_GB = 2.783
LLAMA_RELEASE_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
)


def _free_space_gb(target: Path) -> float:
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free / (1024**3)


def _pick_llama_asset(release_json: dict, use_cuda: bool = False) -> dict:
    assets = release_json.get("assets", [])
    win_zips = [
        a for a in assets
        if a.get("name", "").lower().startswith("llama-")
        and a.get("name", "").lower().endswith(".zip")
        and "win" in a.get("name", "").lower()
        and "x64" in a.get("name", "").lower()
    ]
    if use_cuda:
        preferred = [a for a in win_zips if "cuda-12" in a["name"].lower() or "cu12" in a["name"].lower()]
        if not preferred:
            preferred = [a for a in win_zips if "cuda" in a["name"].lower() or "cu11" in a["name"].lower()]
        if preferred:
            return sorted(preferred, key=lambda a: a.get("size", 0))[0]
    cpu_candidates = [
        a for a in win_zips
        if "win-cpu-x64" in a["name"].lower()
    ]
    if cpu_candidates:
        return cpu_candidates[0]
    fallback_cpu = [
        a for a in win_zips
        if all(tag not in a["name"].lower() for tag in ("cuda", "cu11", "cu12", "vulkan", "sycl", "opencl", "openvino", "rocm", "hip", "arm64"))
    ]
    if fallback_cpu:
        return fallback_cpu[0]
    if win_zips:
        return win_zips[0]
    raise RuntimeError("Không tìm thấy gói Windows x64 zip phù hợp trong bản phát hành llama.cpp.")


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "pipeline-mas-setup/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "pipeline-mas-setup/1.0"})
    print(f"[DOWNLOAD] {url}\n        -> {dest}")
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        chunk_size = 1024 * 1024
        last_pct = -1
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct != last_pct and (pct % 10 == 0 or pct == 100):
                    print(f"  {pct:3d}% ({done / 1e6:.1f} / {total / 1e6:.1f} MB)", flush=True)
                    last_pct = pct
    tmp.replace(dest)
    print(f"[DONE] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def _download_quyet_model(model_dir: Path, dry_run: bool) -> Path:
    dest = model_dir / MODEL_FILENAME
    if dest.exists() and dest.stat().st_size > 2_000_000_000:
        print(f"[SKIP] Model already exists: {dest} ({dest.stat().st_size / 1e9:.3f} GB)")
        return dest
    print(f"[MODEL] {MODEL_REPO}/{MODEL_FILENAME} (~{MODEL_APPROX_GB:.3f} GB) -> {dest}")
    if dry_run:
        return dest
    model_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILENAME,
        local_dir=str(model_dir),
    )
    print(f"[DONE] Model ready at: {downloaded}")
    return Path(downloaded)


def _download_llama_server(llama_dir: Path, use_cuda: bool, dry_run: bool) -> Path:
    exe_matches = list(llama_dir.rglob("llama-server.exe")) if llama_dir.exists() else []
    if exe_matches:
        print(f"[SKIP] llama-server.exe already exists: {exe_matches[0]}")
        return exe_matches[0]

    print(f"[LLAMA] Checking latest release: {LLAMA_RELEASE_API}")
    if dry_run:
        mode = "CUDA" if use_cuda else "CPU"
        print(f"[DRY-RUN] Would download latest llama.cpp Windows x64 ({mode}) zip -> {llama_dir}")
        return llama_dir / "llama-server.exe"

    releases = _fetch_json(LLAMA_RELEASE_API)
    if isinstance(releases, dict):
        releases = [releases]
    release = None
    asset = None
    for rel in releases:
        try:
            asset = _pick_llama_asset(rel, use_cuda=use_cuda)
            release = rel
            break
        except RuntimeError:
            continue
    if release is None or asset is None:
        raise RuntimeError("Không tìm thấy bản phát hành llama.cpp có gói Windows x64 zip phù hợp.")
    print(f"[LLAMA] Selected release={release.get('tag_name')} asset={asset['name']} ({asset.get('size', 0)/1e6:.1f} MB)")

    zip_path = llama_dir / asset["name"]
    _download_file(asset["browser_download_url"], zip_path)
    print(f"[EXTRACT] Extracting {zip_path} -> {llama_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(llama_dir)
    zip_path.unlink(missing_ok=True)

    exe_matches = list(llama_dir.rglob("llama-server.exe"))
    if not exe_matches:
        raise RuntimeError(f"Đã giải nén nhưng không thấy llama-server.exe trong {llama_dir}")
    print(f"[DONE] llama-server ready at: {exe_matches[0]}")
    return exe_matches[0]


def _download_cloudflared(cf_dir: Path, dry_run: bool) -> Path:
    dest = cf_dir / "cloudflared.exe"
    if dest.exists() and dest.stat().st_size > 10_000_000:
        print(f"[SKIP] cloudflared.exe already exists: {dest}")
        return dest
    print(f"[CLOUDFLARED] {CLOUDFLARED_URL} (~38 MB) -> {dest}")
    if dry_run:
        return dest
    _download_file(CLOUDFLARED_URL, dest)
    return dest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tải Quyet-1.0-Medium.Q4_K_M.gguf và llama-server về ổ D:.")
    ap.add_argument("--model-dir", default=r"D:\models\quyet", help="Thư mục lưu file GGUF (mặc định: D:\\models\\quyet)")
    ap.add_argument("--llama-dir", default=r"D:\tools\llama-cpp", help="Thư mục giải nén llama-server (mặc định: D:\\tools\\llama-cpp)")
    ap.add_argument("--cloudflared-dir", default=r"D:\tools\cloudflared", help="Thư mục lưu cloudflared.exe")
    ap.add_argument("--cuda", action="store_true", help="Tải bản llama.cpp CUDA thay vì bản CPU (khuyến nghị giữ CPU để nhường VRAM cho Reranker)")
    ap.add_argument("--with-cloudflared", action="store_true", help="Tải thêm cloudflared.exe (~38 MB) để mở link demo công khai")
    ap.add_argument("--skip-model", action="store_true", help="Bỏ qua tải model GGUF")
    ap.add_argument("--skip-llama", action="store_true", help="Bỏ qua tải llama-server")
    ap.add_argument("--port", type=int, default=8081, help="Cổng hiển thị trong lệnh mẫu llama-server")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra đường dẫn và dung lượng, không tải file")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_dir = Path(args.model_dir)
    llama_dir = Path(args.llama_dir)
    cf_dir = Path(args.cloudflared_dir)

    print(f"[DISK] Free space near {model_dir}: {_free_space_gb(model_dir):.2f} GB")
    print(f"[DISK] Free space near {llama_dir}: {_free_space_gb(llama_dir):.2f} GB")

    model_path = model_dir / MODEL_FILENAME
    llama_exe = llama_dir / "llama-server.exe"

    if not args.skip_model:
        model_path = _download_quyet_model(model_dir, dry_run=args.dry_run)
    if not args.skip_llama:
        llama_exe = _download_llama_server(llama_dir, use_cuda=args.cuda, dry_run=args.dry_run)
    if args.with_cloudflared:
        cf_exe = _download_cloudflared(cf_dir, dry_run=args.dry_run)
        print(f"[CMD] Mở tunnel: \"{cf_exe}\" tunnel --url http://127.0.0.1:8000")

    ngl = -1 if args.cuda else 0
    print("\n=== Lệnh khởi chạy Quyet-1.0-Medium Router local ===")
    print(
        f'"{llama_exe}" -m "{model_path}" --host 127.0.0.1 --port {args.port} '
        f"--ctx-size 2048 --n-gpu-layers {ngl}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

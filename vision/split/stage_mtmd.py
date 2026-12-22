#!/usr/bin/env python3
"""Stage a patched copy of LLAMA_DIR/tools/mtmd into OUT_DIR without modifying LLAMA_DIR."""
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PATCHED = (
    "mtmd.cpp",
    "mtmd-helper.cpp",
    "mtmd-helper-gen.cpp",
    "mtmd-model.h",
    "mtmd-model.cpp",
    "mtmd-subcontext.h",
    "mtmd-subcontext.cpp",
)


def compute_stamp(src: Path, patch_file: Path) -> str:
    h = hashlib.sha256()
    h.update(str(src.resolve()).encode())
    h.update(b"\0")
    h.update(patch_file.read_bytes())
    for name in PATCHED:
        p = src / name
        if not p.is_file():
            raise SystemExit(f"stage_mtmd: missing {p}")
        h.update(b"\0")
        h.update(name.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: stage_mtmd.py LLAMA_DIR OUT_DIR")
    llama_dir = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    src = llama_dir / "tools" / "mtmd"
    patch_file = Path(__file__).resolve().parent / "mtmd.patch"

    stamp = compute_stamp(src, patch_file)
    stamp_file = out_dir / ".stamp"
    if stamp_file.is_file() and stamp_file.read_text().strip() == stamp:
        return

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=".mtmd-stage-"))
    try:
        for p in src.iterdir():
            if p.is_file() and p.name.startswith("mtmd") and p.suffix in (".cpp", ".h") and p.name != "mtmd-cli.cpp":
                shutil.copy2(p, tmp / p.name)
        for sub in ("debug", "models"):
            if (src / sub).is_dir():
                shutil.copytree(src / sub, tmp / sub)
        res = subprocess.run(
            ["patch", "-p1", "--batch", "--forward", "--no-backup-if-mismatch"],
            input=patch_file.read_bytes(),
            cwd=tmp,
            capture_output=True,
        )
        if res.returncode != 0:
            sys.stderr.write(res.stdout.decode(errors="replace"))
            sys.stderr.write(res.stderr.decode(errors="replace"))
            raise SystemExit(
                f"stage_mtmd: {patch_file.name} did not apply cleanly to {src} "
                "(expected llama.cpp 3ea58b12 or a compatible mtmd)"
            )
        (tmp / ".stamp").write_text(stamp + "\n")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        tmp.rename(out_dir)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp)
        raise


if __name__ == "__main__":
    main()

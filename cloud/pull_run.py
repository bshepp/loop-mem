"""Copy a cloud run's outputs from the runs repo into the run's output directory here.

    uv run --no-sync python cloud/pull_run.py <config yaml> [dataset repo]

The config names the run id and the output directory. Files already here with the same size are left alone, so
this can be repeated while the job is still writing. Arrays (``*.npz``) come too; git ignores them.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import yaml

RUNS_REPO = "bshepp/loop-mem-runs"


def main() -> None:
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
    repo = sys.argv[2] if len(sys.argv) > 2 else RUNS_REPO
    from huggingface_hub import snapshot_download

    in_repo = f"runs/{cfg['run_id']}"
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{in_repo}/**"], local_dir=scratch)) / in_repo
        if not source.exists():
            raise SystemExit(f"nothing under {in_repo} in {repo}")
        target = Path(cfg["output_dir"])
        copied = 0
        for path in source.rglob("*"):
            if path.is_file():
                to = target / path.relative_to(source)
                if not to.exists() or to.stat().st_size != path.stat().st_size or path.suffix in (".json", ".log", ".md"):
                    to.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, to)
                    copied += 1
    print(f"{copied} files copied into {target}")


if __name__ == "__main__":
    main()

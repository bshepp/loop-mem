"""Upload an archive of the current commit to the runs repo, for ``cloud/job.py`` to run.

    uv run --no-sync python cloud/push_code.py [dataset repo]

Refuses when a tracked file differs from the commit: a job runs a commit, so that its manifest can name one. Prints
the two arguments ``cloud/job.py`` needs to find the archive and check it.
"""

import hashlib
import json
import subprocess
import sys

RUNS_REPO = "bshepp/loop-mem-runs"


def main() -> None:
    repo = sys.argv[1] if len(sys.argv) > 1 else RUNS_REPO
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip():
        raise SystemExit("tracked files differ from HEAD: commit first")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    archive = subprocess.run(["git", "archive", "--format=tar.gz", "HEAD"], capture_output=True, check=True).stdout
    from huggingface_hub import HfApi

    HfApi().upload_file(
        path_or_fileobj=archive,
        path_in_repo=f"code/{commit}.tar.gz",
        repo_id=repo,
        repo_type="dataset",
        commit_message=f"code at {commit[:12]}",
    )
    print(json.dumps({"repo": repo, "commit": commit, "code_sha256": hashlib.sha256(archive).hexdigest()}))


if __name__ == "__main__":
    main()

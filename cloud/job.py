# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface_hub==1.12.0",  # 2.5.0 cannot fetch a private repo's large files from inside a job (2026-12-01)
#     "pyyaml>=6.0",
# ]
# ///
"""Run one loopmem run on a Hugging Face Job, from an archive of a commit, and keep what it writes.

    uv run --no-sync python cloud/push_code.py          # uploads the archive of HEAD, prints the arguments below
    hf jobs uv run --flavor a10g-small --timeout 2h --secrets HF_TOKEN -d cloud/job.py '<json>'

The one argument is a JSON object:

    repo          dataset repo that holds the code archives (``code/<commit>.tar.gz``) and the outputs
                  (``runs/<run_id>/``)
    commit        the commit to run; ``code_sha256`` is the hash of its archive and is checked
    group         dependency group to install next to the base ones (``huginn`` or ``inkling``)
    module        the run script, e.g. ``loopmem.runs.huginn_phase2``
    config        its config file, relative to the repository root
    models        list of ``[repo, revision, [file patterns]]`` to fetch into the Hugging Face cache first
    inputs        list of ``[run id, directory]``: outputs of earlier runs this one reads, copied from the repo into
                  the directory their own config names (optional)
    upload_every  seconds between uploads of the output directory (default 600)

What it does, in order: fetch and unpack the archive; install the locked environment with ``uv sync --frozen`` (the
versions in ``uv.lock``, the ones the tests ran with); fetch the pinned model files; copy back whatever an earlier
job of the same run id left in the repo, so that the run resumes; start the run script; upload new and changed
output files while it runs and once more when it ends. The job's exit code is the run script's.

A job that reaches its time limit is killed without notice. What it had uploaded by then is in the repo, and
starting the same command again continues from there.

Nothing here knows about a particular model. The check that a model's own code is the code that was read and
reviewed is in the run scripts (``loopmem.hooks.huginn``), and runs here as it does on the workstation.
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

WORK = Path("/tmp/loopmem")


def log(message: str) -> None:
    print(f"[job {time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command: list[str], **kwargs) -> None:
    log("$ " + " ".join(command))
    subprocess.run(command, check=True, **kwargs)


class Uploader:
    """Uploads the files of a directory that are new or have changed since they were last uploaded."""

    def __init__(self, api, repo: str, folder: Path, path_in_repo: str):
        self.api, self.repo, self.folder, self.path_in_repo = api, repo, folder, path_in_repo
        self.sent: dict[str, tuple[int, int]] = {}
        self.lock = threading.Lock()

    def mark_as_sent(self) -> None:
        """Take what is in the folder now as already in the repo (it has just been copied from there)."""
        self.sent = self._state()

    def _state(self) -> dict[str, tuple[int, int]]:
        state = {}
        for path in self.folder.rglob("*"):
            if path.is_file():
                stat = path.stat()
                state[path.relative_to(self.folder).as_posix()] = (stat.st_size, stat.st_mtime_ns)
        return state

    def upload(self, note: str) -> None:
        with self.lock:
            state = self._state()
            changed = [name for name, stamp in state.items() if self.sent.get(name) != stamp]
            if not changed:
                return
            try:
                self.api.upload_folder(
                    repo_id=self.repo,
                    repo_type="dataset",
                    folder_path=str(self.folder),
                    path_in_repo=self.path_in_repo,
                    allow_patterns=changed,
                    commit_message=f"{self.path_in_repo}: {note} ({len(changed)} files)",
                )
            except Exception as exc:  # noqa: BLE001  a failed upload is tried again at the next turn
                log(f"upload failed, will retry: {type(exc).__name__}: {exc}")
                return
            for name in changed:
                self.sent[name] = state[name]
            log(f"uploaded {len(changed)} files ({note})")


def main() -> int:
    args = json.loads(sys.argv[1])
    started = time.time()
    import yaml
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    repo = args["repo"]

    # 1. the code: an archive of one commit, checked against the hash it was uploaded with
    archive = Path(hf_hub_download(repo, f"code/{args['commit']}.tar.gz", repo_type="dataset"))
    found = sha256(archive)
    if found != args["code_sha256"]:
        raise SystemExit(f"code archive hash {found} is not the expected {args['code_sha256']}")
    tree = WORK / "repo"
    shutil.rmtree(tree, ignore_errors=True)
    tree.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        tar.extractall(tree, filter="data")
    log(f"code at commit {args['commit']} unpacked ({time.time() - started:.0f}s)")

    # 2. the locked environment
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    run(["uv", "sync", "--frozen", "--no-dev", "--group", args["group"], "--python", "3.12"], cwd=tree, env=env)
    python = tree / ".venv" / "bin" / "python"
    log(f"environment installed ({time.time() - started:.0f}s)")
    if shutil.which("nvidia-smi"):  # absent on a CPU machine
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], check=False)

    # 3. the models, at pinned revisions
    for model_repo, revision, patterns in args.get("models", []):
        path = snapshot_download(model_repo, revision=revision, allow_patterns=patterns or None)
        log(f"{model_repo}@{revision[:12]} at {path} ({time.time() - started:.0f}s)")

    # 4. what an earlier job of this run left
    cfg = yaml.safe_load((tree / args["config"]).read_text(encoding="utf-8"))
    run_id, out_dir = cfg["run_id"], tree / cfg["output_dir"]
    in_repo = f"runs/{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    earlier = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{in_repo}/**"], local_dir=WORK / "earlier")) / in_repo
    if earlier.exists():
        shutil.copytree(earlier, out_dir, dirs_exist_ok=True)
    for other_id, directory in args.get("inputs", []):
        found = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=[f"runs/{other_id}/**"], local_dir=WORK / "inputs")) / "runs" / other_id
        if not found.exists():
            raise SystemExit(f"input run {other_id} is not in {repo}")
        shutil.copytree(found, tree / directory, dirs_exist_ok=True)
        log(f"input run {other_id} copied into {directory} ({sum(1 for f in found.rglob('*') if f.is_file())} files)")
    uploader = Uploader(api, repo, out_dir, in_repo)
    uploader.mark_as_sent()
    log(f"{len(uploader.sent)} files of an earlier job restored into {cfg['output_dir']}")

    # 5. the run, its output copied to the job log and to run.log
    child_env = {**env, "LOOPMEM_GIT_COMMIT": args["commit"], "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    command = [str(python), "-u", "-m", args["module"], args["config"]]
    log("$ " + " ".join(command))
    child = subprocess.Popen(command, cwd=tree, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    signal.signal(signal.SIGTERM, lambda *_: child.terminate())

    stop = threading.Event()

    def upload_while_running() -> None:
        while not stop.wait(args.get("upload_every", 600)):
            uploader.upload("in progress")

    threading.Thread(target=upload_while_running, daemon=True).start()
    with open(out_dir / "run.log", "a", encoding="utf-8", newline="\n") as run_log:
        run_log.write(f"--- job started {time.strftime('%Y-%m-%d %H:%M:%S')} UTC, commit {args['commit']} ---\n")
        for line in child.stdout:
            print(line, end="", flush=True)
            run_log.write(line)
            run_log.flush()
    code = child.wait()
    stop.set()
    log(f"run script ended with code {code} after {time.time() - started:.0f}s in all")
    (out_dir / "job.json").write_text(
        json.dumps({"arguments": args, "exit_code": code, "seconds": round(time.time() - started), "ended": time.strftime("%Y-%m-%d %H:%M:%S UTC")}, indent=1),
        encoding="utf-8",
        newline="\n",
    )
    uploader.upload("ended" if code == 0 else f"ended with code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())

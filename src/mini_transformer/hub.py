import os
import time
from concurrent.futures import Future
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

LATEST_NAME = "latest.pt"


class HubSync:
    def __init__(self, repo_id: str, push_every_minutes: float, staging_dir: Path):
        self.repo_id = repo_id
        self.push_every_seconds = push_every_minutes * 60
        self.staging_dir = staging_dir
        self.api = HfApi()
        self.last_push = time.monotonic()
        self.last_pushed_step: int | None = None
        self.n_pushes = 0
        self.pending: Future | None = None

        self.api.create_repo(repo_id, private=True, exist_ok=True)
        print(f"Hub sync enabled: https://huggingface.co/{repo_id} (every {push_every_minutes} min)")

    def maybe_push(self, checkpoint_path: Path, step: int, force: bool = False, summary: str = "") -> None:
        """summary ends up in the commit title, so the repo history on the website shows the progress."""
        if step == self.last_pushed_step:
            return
        if not force and time.monotonic() - self.last_push < self.push_every_seconds:
            return
        if self.pending is not None and not self.pending.done():
            if not force:
                print(f"Hub: previous upload still running, skipping push of step {step}")
                return
            self.wait()

        # hard link: the upload keeps working even if prune_checkpoints deletes the original meanwhile
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.n_pushes += 1
        staged = self.staging_dir / f"push{self.n_pushes}_{checkpoint_path.name}"
        os.link(checkpoint_path, staged)

        self.last_push = time.monotonic()
        self.last_pushed_step = step
        future = self.api.upload_file(
            path_or_fileobj=str(staged),
            path_in_repo=LATEST_NAME,
            repo_id=self.repo_id,
            commit_message=f"step {step} · {summary}" if summary else f"step {step}",
            run_as_future=True,
        )
        future.add_done_callback(lambda f: self._upload_done(f, staged, step))
        self.pending = future

    def _upload_done(self, future: Future, staged: Path, step: int) -> None:
        staged.unlink(missing_ok=True)
        if future.exception() is not None:
            # never crash training because of the network, the checkpoint is still on disk
            print(f"\nHub: upload of step {step} FAILED: {future.exception()}")
        else:
            print(f"\nHub: uploaded step {step} to {self.repo_id}/{LATEST_NAME}")

    def push_final(self, files: dict[str, Path]) -> None:
        for path_in_repo, local_path in files.items():
            if local_path.exists():
                self.api.upload_file(path_or_fileobj=str(local_path), path_in_repo=path_in_repo,
                                     repo_id=self.repo_id, commit_message=f"final: {path_in_repo}")
                print(f"Hub: uploaded {path_in_repo}")

    def wait(self) -> None:
        if self.pending is not None and not self.pending.done():
            print("Hub: waiting for the running upload to finish...")
            try:
                self.pending.result()
            except Exception:
                pass  # already reported in _upload_done


def download_latest(repo_id: str, dest_dir: Path) -> Path | None:
    try:
        path = hf_hub_download(repo_id=repo_id, filename=LATEST_NAME, local_dir=dest_dir / "from_hub")
    except (EntryNotFoundError, RepositoryNotFoundError):
        return None
    return Path(path)

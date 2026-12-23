import torch

from mini_transformer.checkpoint import latest_checkpoint, list_checkpoints, load_checkpoint, save_checkpoint


def test_save_and_load_roundtrip(tmp_path):
    state = {"model": {"w": torch.arange(4.0)}, "global_step": 7}
    path = save_checkpoint(state, tmp_path, step=7, keep_last=3)

    loaded = load_checkpoint(path, torch.device("cpu"))
    assert loaded["global_step"] == 7
    assert torch.equal(loaded["model"]["w"], torch.arange(4.0))
    assert not list(tmp_path.glob("*.tmp"))


def test_latest_is_by_step_not_by_name(tmp_path):
    for step in [9, 10, 100]:
        save_checkpoint({"global_step": step}, tmp_path, step=step, keep_last=0)
    latest = latest_checkpoint(tmp_path)
    assert latest is not None and latest.name == "ckpt_step_00000100.pt"


def test_prune_keeps_last_n(tmp_path):
    for step in range(1, 6):
        save_checkpoint({"global_step": step}, tmp_path, step=step, keep_last=2)
    assert [p.name for p in list_checkpoints(tmp_path)] == ["ckpt_step_00000004.pt", "ckpt_step_00000005.pt"]


def test_no_checkpoints(tmp_path):
    assert latest_checkpoint(tmp_path) is None
    assert latest_checkpoint(tmp_path / "missing") is None

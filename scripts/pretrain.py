import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.network.model import Model
from src.training import report
from src.training.loading import random_windows
from src.training.pooled import placement_note, pooled_split
from src.training.pretrainer import Pretrainer, pretrain_epoch, pretrain_validate
from src.training.trainer import (
    get_device,
    make_optimizer,
    model_kwargs,
    save_checkpoint,
    schedule_note,
    steps_per_epoch,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain the model's front-end and S5 blocks on pretrain.parquet "
                                     "(params.yaml pretrain: and model:); scripts/train.py starts from the weights.")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    params = yaml.safe_load(args.params.read_text())
    p = params["pretrain"]
    torch.manual_seed(p["seed"])
    torch.set_num_threads(p["threads"])
    rng = np.random.default_rng(p["seed"])
    run = Path(p["out"])
    run.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.params, run / "params.yaml")

    # data, model, optimizer
    train, val, _, info = pooled_split(Path(p["data"]), p["val_percent"], p["seed"], dataset="pretrain",
                                       min_placement_score=p.get("min_placement_score"))
    fs, label_fs = info["fs"], info["label_fs"]
    r = fs // label_fs
    frames, burn_in = int(p["window_s"] * label_fs), int(p["burn_in_s"] * label_fs)
    window = round(p["envelope_s"] * fs)  # the target envelope, in EMG samples
    horizons = [round(h * label_fs) for h in p["horizons_s"]]
    corruption = {**p["corruption"], "span_frames": tuple(round(s * label_fs) for s in p["corruption"]["span_s"])}
    settings = {"augmentation": p.get("augmentation"), "corruption": corruption}

    kwargs = model_kwargs(params["model"], fs, r)
    model = Model(**kwargs)
    channels = train[0]["emg"].shape[1]
    pretrainer = Pretrainer(model, channels, horizons)
    device = get_device(p.get("device", "auto"))
    pretrainer.to(device)
    n_steps = steps_per_epoch(p["windows"], p["batch"])
    optimizer, schedule = make_optimizer(pretrainer, p["lr"], p["lr_dynamics"], p["weight_decay"],
                                         p["epochs"] * n_steps, p.get("lr_spatial"), p.get("schedule"))
    hours = sum(len(s["labels"]) for s in train) / label_fs / 3600
    data = {"data": f"{p['data']}/pretrain.parquet: {fs} Hz -> {label_fs} Hz (r {r})",
            "segments": f"{hours:.1f} h train; {len(train)} train, {len(val)} val", "run": str(run),
            "placement": placement_note(p.get("min_placement_score"), info.get("dropped")),
            "schedule": schedule_note(p.get("schedule")),
            "target": f"clean envelope ({p['envelope_s']} s) at +{', +'.join(map(str, p['horizons_s']))} s",
            "corruption": f"up to {corruption['channels']} channels, {corruption['spans']} spans of "
                          f"{p['corruption']['span_s'][0]}-{p['corruption']['span_s'][1]} s zeroed",
            "device": f"{device}{' (bf16 mixed precision)' if p.get('amp') and device.type == 'cuda' else ''}"}
    report.setup("pretrain", data, model, kwargs, p)
    val_data = list(random_windows(val, p["val_windows"], frames, r, p["batch"], np.random.default_rng(p["seed"])))

    # pretraining
    log_file = (run / "log.csv").open("w", newline="")
    log = csv.writer(log_file)
    log.writerow(["epoch", "train_loss", "val_loss", "seconds"])
    best = np.inf
    report.pretrain_header()
    for epoch in range(p["epochs"]):
        start = time.time()
        batches = random_windows(train, p["windows"], frames, r, p["batch"], rng)
        with report.epoch_progress() as progress:
            task = progress.add_task("", total=n_steps, epoch=epoch, loss=float("nan"))

            def on_step(loss: float, task=task) -> None:
                progress.update(task, advance=1, loss=loss)

            train_loss = pretrain_epoch(pretrainer, batches, optimizer, schedule, r, window, burn_in, settings, rng,
                                        on_step=on_step, amp=p.get("amp", False))
        val_loss = pretrain_validate(pretrainer, val_data, r, window, burn_in, settings, p["seed"])
        seconds = time.time() - start
        log.writerow([epoch, train_loss, val_loss, round(seconds, 1)])
        log_file.flush()
        is_best = val_loss < best
        report.pretrain_row(epoch, train_loss, val_loss, schedule.get_last_lr()[0], seconds, is_best)
        if is_best:  # the model alone (front-end, S5 blocks; its joint head untrained): what train.py starts from
            best = val_loss
            save_checkpoint(run / "model.pt", model, kwargs, epoch=epoch, val_loss=val_loss, horizons=horizons,
                            pretrain_head=pretrainer.head.state_dict(), envelope_window=window)
    report.console.print(f"best epoch saved -> {run / 'model.pt'} (params.yaml train: init)")


if __name__ == "__main__":
    main()

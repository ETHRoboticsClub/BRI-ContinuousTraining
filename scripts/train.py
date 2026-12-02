import argparse
import csv
import shutil
import time
from pathlib import Path

import layertrace as lt
import numpy as np
import torch
import yaml

from src.network.model import Model
from src.training import report
from src.training.loading import probe_batches, random_windows, subject_split
from src.training.pooled import placement_note, pooled_split
from src.training.trainer import (
    get_device,
    is_finger_flexion,
    joint_scores,
    load_model,
    load_pretrained,
    make_optimizer,
    model_kwargs,
    predict_by_subject,
    save_checkpoint,
    schedule_note,
    steps_per_epoch,
    subject_scores,
    train_epoch,
    validate,
)


def load_data(p: dict, subject: str | None):
    """Within-subject on `subject` ("<dataset>/<subject>"), or pooled over the subjects of regression.parquet."""
    if subject:
        return subject_split(Path(p["data"]), subject, p["within_subject"], p["val_repetition"],
                             p["exclude_joints"])
    return pooled_split(Path(p["data"]), p["val_percent"], p["seed"], exclude=p["exclude_joints"], val_intact=True,
                        min_placement_score=p.get("min_placement_score"))


def last_block(model: Model) -> str:
    """The layertrace probe name of the last S5 block: "block" alone, "blocks.<i>.block" when there are several."""
    return f"blocks.{len(model.blocks) - 1}.block" if len(model.blocks) > 1 else "block"


def keep_rank(result, model: Model, latest: dict) -> None:
    """latest["rank"]: the effective rank of the last S5 block, from a probes.run result as soon as it is ready (a
    Future when the probes run in the background: then the epoch table shows the last finished one)."""
    def take(values: dict) -> None:
        latest["rank"] = values.get(last_block(model), {}).get("effective_rank", latest["rank"])

    if isinstance(result, dict):
        take(result)
    else:
        result.add_done_callback(lambda done: take(done.result()) if done.exception() is None else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the S5 model (params.yaml train: and model:): pooled over "
                                     "many subjects, or within one subject.")
    parser.add_argument("--subject", help='e.g. "ninapro_db8/s01": within-subject; default: params train: subject')
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    params = yaml.safe_load(args.params.read_text())
    p = params["train"]
    subject = args.subject or p.get("subject")
    torch.manual_seed(p["seed"])
    torch.set_num_threads(p["threads"])
    rng = np.random.default_rng(p["seed"])
    run = Path(p["out"]) / (subject.replace("/", "_") if subject else "pooled")
    run.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.params, run / "params.yaml")  # what this run was trained with

    # data, model, optimizer
    train, val, test, info = load_data(p, subject)
    fs, label_fs = info["fs"], info["label_fs"]
    r = fs // label_fs
    frames, burn_in = int(p["window_s"] * label_fs), int(p["burn_in_s"] * label_fs)
    kwargs = model_kwargs(params["model"], fs, r)
    model = Model(**kwargs)
    if p.get("init"):  # from scripts/pretrain.py: the front-end and S5 blocks pretrained, the joint head new
        load_pretrained(model, Path(p["init"]), kwargs)
    device = get_device(p.get("device", "auto"))
    model.to(device)
    optimizer, schedule = make_optimizer(model, p["lr"], p["lr_dynamics"], p["weight_decay"],
                                         p["epochs"] * steps_per_epoch(p["windows"], p["batch"]), p.get("lr_spatial"),
                                         p.get("schedule"))
    hours = sum(len(s["labels"]) for s in train) / label_fs / 3600
    data = {"data": f"{p['data']}: {fs} Hz -> {label_fs} Hz (r {r})",
            "segments": f"{hours:.2f} h train; {len(train)} train, {len(val)} val, {len(test)} test", "run": str(run),
            "init": p.get("init") or "random (no pretraining)",
            "schedule": schedule_note(p.get("schedule")),
            "placement": placement_note(p.get("min_placement_score"), info.get("dropped")),
            "device": f"{device}{' (bf16 mixed precision)' if p.get('amp') and device.type == 'cuda' else ''}"}
    report.setup(subject or "pooled", data, model, kwargs, p)

    # probes: the layers decorated with @lt.probe in src/network (metrics in src/network/probing.py)
    background = p.get("probe_background", "auto")  # auto: on CUDA, where the CPU is free while the GPU trains
    probes = lt.Probes(run, class_names=info["classes"], profile=p.get("probe_profile", False),
                       background=device.type == "cuda" if background == "auto" else bool(background))
    latest = {"rank": float("nan")}
    val_probe = probe_batches(val, frames, r, n_windows=32)
    # validation, to pick the best epoch: pooled, a fixed set of windows per dataset, as many each (one batched pass;
    # whole recordings take longer than the epoch); within-subject, its few short blocks whole
    val_rng = np.random.default_rng(p["seed"])
    datasets = sorted({s["group"]["dataset"] for s in val})
    val_sets = {subject: val} if subject else {
        d: list(random_windows([s for s in val if s["group"]["dataset"] == d], p["val_windows"] // len(datasets),
                               frames, r, p["batch"], val_rng)) for d in datasets}

    # training
    log_file = (run / "log.csv").open("w", newline="")
    log = csv.writer(log_file)
    log.writerow(["epoch", "train_loss", "val_loss", "val_r", "val_finger_r", *(f"finger_r_{s}" for s in val_sets),
                  "seconds"])
    best = -np.inf
    n_steps = steps_per_epoch(p["windows"], p["batch"])
    report.epoch_header(list(val_sets))
    for epoch in range(p["epochs"]):
        start = time.time()
        batches = random_windows(train, p["windows"], frames, r, p["batch"], rng)
        with report.epoch_progress() as progress:
            task = progress.add_task("", total=n_steps, epoch=epoch, loss=float("nan"))
            def on_step(loss: float, task=task) -> None:
                progress.update(task, advance=1, loss=loss)

            augmentation = p.get("augmentation")
            train_loss = train_epoch(model, batches, optimizer, schedule, burn_in, augmentation, on_step=on_step,
                                     amp=p.get("amp", False))
        val_scores = validate(model, val_sets, burn_in)
        seconds = time.time() - start

        log.writerow([epoch, train_loss, val_scores["loss"], val_scores["r"], val_scores["finger_r"],
                      *val_scores["sets"].values(), round(seconds, 1)])
        log_file.flush()  # readable while training runs
        keep_rank(probes.run(model, val_probe, epoch), model, latest)  # captured now, computed while training goes on
        is_best = val_scores["finger_r"] > best  # the finger flexions: the joints every dataset labels alike
        report.epoch_row(epoch, train_loss, val_scores, latest["rank"], schedule.get_last_lr()[0], seconds, is_best)
        if is_best:
            best = val_scores["finger_r"]
            save_checkpoint(run / "model.pt", model, kwargs, epoch=epoch, val_finger_r=val_scores["finger_r"])

    # test, with the best weights
    best_model, checkpoint = load_model(run / "model.pt")
    model.load_state_dict(best_model.state_dict())  # into the model on the device
    with report.console.status(f"testing on {len(test)} recordings, each run whole as it streams"):
        probes.run(model, probe_batches(test, frames, r, n_windows=32), "test")
        probes.close()  # the background runs written before the results
        by_subject = predict_by_subject(model, test, burn_in)
    rows = joint_scores(*(np.concatenate([x[i] for x in by_subject.values()]) for i in (1, 2, 3)))
    with (run / "test_joints.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["joint", "r", "rmse", "rmse_deg"])
        writer.writeheader()
        writer.writerows(rows)
    report.test_results(rows, is_finger_flexion, checkpoint["epoch"], checkpoint["val_finger_r"])
    if not subject:  # cross-subject: per test subject, per dataset and intact vs amputee
        subjects = subject_scores(by_subject)
        with (run / "test_subjects.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(subjects[0]))
            writer.writeheader()
            writer.writerows(subjects)
        report.subject_results(subjects)
    report.console.print(f"-> {run}")


if __name__ == "__main__":
    main()

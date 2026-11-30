#Step 3: train the U-Net on TRAIN_LOCATIONS, validate on VAL_LOCATIONS after every epoch.
#Writes RUNS_DIR/<timestamp>/: config.py copy, log.csv, best.pt (highest val score_pct), last.pt.
#Epoch = one pass through all training pings. Batch = BATCH_SIZE pings per weight update (per GPU).
#Augmentation = small random gain and noise changes and random turns, so the net memorises less.
#One GPU: python 3_train.py. Several GPUs: torchrun --standalone --nproc_per_node=4 3_train.py (one process per GPU,
#each trains on its own share of the pings, gradients are averaged). --resume continues a run that hit a time limit.
import argparse
import datetime
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist

import config
from echo_ml import data, metrics, model

QUICK_EPOCHS = 2  #epochs with --quick
QUICK_PINGS = 64  #training and validation pings with --quick
LOG_COLUMNS = ["score_pct"] + [f"hit_{lo}-{lo + 1}m_pct" for lo in range(5)] + ["range_error_cm", "missed_obstacle_pct", "false_alarm_pct"]


def main():
    parser = argparse.ArgumentParser(description="Step 3: train the U-Net.")
    parser.add_argument("--quick", action="store_true",
                        help=f"{QUICK_EPOCHS} epochs on {QUICK_PINGS} pings, to check that everything runs")
    parser.add_argument("--epochs", type=int, default=config.MAX_EPOCHS, help="maximum epochs, for short comparison runs")
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue this run from its last.pt (same --epochs as at the start)")
    args = parser.parse_args()

    #torchrun sets LOCAL_RANK: one process per GPU. Without torchrun: one process, as before.
    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        cuda = torch.cuda.is_available()
        dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(hours=1))  #others wait while rank 0 validates
        rank = dist.get_rank()
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if cuda else torch.device("cpu")
        if cuda:
            torch.cuda.set_device(device)
    else:
        rank, device = 0, model.choose_device()
    main_process = rank == 0  #only this one validates, logs and saves
    say = print if main_process else (lambda *a, **k: None)
    torch.manual_seed(config.SEED + rank)  #different augmentation per GPU; DDP copies rank 0's start weights to all
    say(f"Device: {device}" + (f", {dist.get_world_size()} processes" if ddp else ""))

    train_set = data.EchoDataset(config.TRAIN_LOCATIONS, augment=True)
    val_set = data.EchoDataset(config.VAL_LOCATIONS)
    max_epochs = args.epochs
    if args.quick:
        train_set = torch.utils.data.Subset(train_set, range(min(QUICK_PINGS, len(train_set))))
        val_set = torch.utils.data.Subset(val_set, range(min(QUICK_PINGS, len(val_set))))
        max_epochs = QUICK_EPOCHS
    say(f"Pings: {len(train_set)} training, {len(val_set)} validation")
    sampler = torch.utils.data.distributed.DistributedSampler(train_set, seed=config.SEED) if ddp else None  #new order each epoch
    workers = 0 if os.name == "nt" else config.NUM_WORKERS  #Windows would copy the whole dataset into every worker
    loader_args = dict(batch_size=config.BATCH_SIZE, num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    train_loader = torch.utils.data.DataLoader(train_set, shuffle=sampler is None, sampler=sampler, **loader_args)
    val_loader = torch.utils.data.DataLoader(val_set, **loader_args)

    net = model.UNet().to(device)
    say(f"Model: {sum(p.numel() for p in net.parameters()):,} weights")
    optimiser = torch.optim.AdamW(net.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max_epochs)  #learning rate falls to 0
    amp = device.type == "cuda"  #mixed precision: about 2x faster on the GPU, the loss stays float32
    scaler = torch.amp.GradScaler(enabled=amp)

    start_epoch, best_score, epochs_without_improvement = 1, -1.0, 0
    if args.resume:
        run_dir = args.resume
        checkpoint = torch.load(os.path.join(run_dir, "last.pt"), map_location=device)
        net.load_state_dict(checkpoint["model"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, best_score = checkpoint["epoch"] + 1, checkpoint["best_score"]
        epochs_without_improvement = checkpoint["epochs_without_improvement"]
        say(f"Resuming {run_dir} at epoch {start_epoch}")
    else:
        run_dir = os.path.join(config.RUNS_DIR, time.strftime("%Y%m%d-%H%M%S") + f"-{config.BASE_CHANNELS}ch")  #width: two runs started together got one folder
        if main_process:
            os.makedirs(run_dir)
            shutil.copy(config.__file__, run_dir)
            with open(os.path.join(run_dir, "log.csv"), "w") as log:
                log.write(",".join(["epoch", "train_loss", "val_loss"] + [f"val_{c}" for c in LOG_COLUMNS] + ["seconds"]) + "\n")
    log_path = os.path.join(run_dir, "log.csv")
    plain = net  #the network itself, for validation and saving
    if ddp:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[device.index] if amp else None)
    say(f"Run folder: {run_dir}")
    say("epoch  train_loss  val_loss " + " ".join(f"{c.replace('_pct', '%').replace('_cm', ' cm'):>12}" for c in LOG_COLUMNS) + "  seconds")

    for epoch in range(start_epoch, max_epochs + 1):
        start = time.time()
        if ddp:
            sampler.set_epoch(epoch)  #a different shuffle every epoch, the same on all GPUs
        net.train()  #BatchNorm uses batch statistics while training
        train_losses = []
        for image, target_bin, mask in train_loader:
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = net(image.to(device, non_blocking=True))
            loss = model.masked_soft_cross_entropy(logits.float(), target_bin.to(device), mask.to(device))
            optimiser.zero_grad()
            scaler.scale(loss).backward()  #scaled so small float16 gradients do not round to 0
            scaler.step(optimiser)
            scaler.update()
            train_losses.append(loss.item())
        scheduler.step()

        stop = torch.zeros(1, device=device)
        if main_process:
            val = model.predict(plain, val_loader, device)
            val_metrics = metrics.scan_metrics(val["range_m"], val["valid"], val["target_bin"], val["mask"])
            columns = [val_metrics[c] for c in LOG_COLUMNS]
            print(f"{epoch:5d}  {np.mean(train_losses):10.4f}  {val['loss']:8.4f} " + " ".join(f"{v:12.1f}" for v in columns)
                  + f"  {time.time() - start:7.0f}", flush=True)
            with open(log_path, "a") as log:
                log.write(f"{epoch},{np.mean(train_losses):.4f},{val['loss']:.4f}," + ",".join(f"{v:.2f}" for v in columns)
                          + f",{time.time() - start:.0f}\n")

            #Select on score_pct, not val loss (rises while the scan gets better) and not range error
            #(only counts reported directions, so a net that reports almost nothing would win).
            if val_metrics["score_pct"] > best_score:
                best_score, epochs_without_improvement = val_metrics["score_pct"], 0
                model.save_checkpoint(os.path.join(run_dir, "best.pt"), plain, epoch, val_metrics)
            else:
                epochs_without_improvement += 1
            model.save_checkpoint(os.path.join(run_dir, "last.pt"), plain, epoch, val_metrics,
                                  optimiser=optimiser.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                                  best_score=best_score, epochs_without_improvement=epochs_without_improvement)
            if epochs_without_improvement >= config.EARLY_STOP_PATIENCE:
                print(f"Stopping early: no improvement for {config.EARLY_STOP_PATIENCE} epochs")
                stop[0] = 1
        if ddp:
            dist.broadcast(stop, 0)  #all processes stop together
        if stop.item():
            break

    say(f"Best validation score: {best_score:.1f}%. Next: python 4_evaluate.py {run_dir}")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

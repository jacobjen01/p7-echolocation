#Step 3: train the U-Net on TRAIN_LOCATIONS, validate on VAL_LOCATIONS after every epoch.
#Writes RUNS_DIR/<timestamp>/: config.py copy, log.csv, best.pt (highest val score_pct), last.pt.
#Epoch = one pass through all training pings. Batch = BATCH_SIZE pings per weight update.
#Augmentation = small random gain and noise changes on training pings, so the net memorises less.
import argparse
import os
import shutil
import time

import numpy as np
import torch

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
    args = parser.parse_args()

    torch.manual_seed(config.SEED)  #same data order, augmentation and start weights every run
    device = model.choose_device()
    print(f"Device: {device}")

    train_set = data.EchoDataset(config.TRAIN_LOCATIONS, augment=True)
    val_set = data.EchoDataset(config.VAL_LOCATIONS)
    max_epochs = args.epochs
    if args.quick:
        train_set = torch.utils.data.Subset(train_set, range(min(QUICK_PINGS, len(train_set))))
        val_set = torch.utils.data.Subset(val_set, range(min(QUICK_PINGS, len(val_set))))
        max_epochs = QUICK_EPOCHS
    print(f"Pings: {len(train_set)} training, {len(val_set)} validation")
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=config.BATCH_SIZE, shuffle=True)  #new order each epoch
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=config.BATCH_SIZE)

    net = model.UNet().to(device)
    print(f"Model: {sum(p.numel() for p in net.parameters()):,} weights")
    optimiser = torch.optim.AdamW(net.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=max_epochs)  #learning rate falls to 0

    run_dir = os.path.join(config.RUNS_DIR, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir)
    shutil.copy(config.__file__, run_dir)
    log_path = os.path.join(run_dir, "log.csv")
    with open(log_path, "w") as log:
        log.write(",".join(["epoch", "train_loss", "val_loss"] + [f"val_{c}" for c in LOG_COLUMNS] + ["seconds"]) + "\n")
    print(f"Run folder: {run_dir}")
    print("epoch  train_loss  val_loss " + " ".join(f"{c.replace('_pct', '%').replace('_cm', ' cm'):>12}" for c in LOG_COLUMNS) + "  seconds")

    best_score, epochs_without_improvement = -1.0, 0
    for epoch in range(1, max_epochs + 1):
        start = time.time()
        net.train()  #BatchNorm uses batch statistics while training
        train_losses = []
        for image, target_bin, mask in train_loader:
            loss = model.masked_soft_cross_entropy(net(image.to(device)), target_bin.to(device), mask.to(device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            train_losses.append(loss.item())
        scheduler.step()

        val = model.predict(net, val_loader, device)
        val_metrics = metrics.scan_metrics(val["range_m"], val["valid"], val["target_bin"], val["mask"])
        columns = [val_metrics[c] for c in LOG_COLUMNS]
        print(f"{epoch:5d}  {np.mean(train_losses):10.4f}  {val['loss']:8.4f} " + " ".join(f"{v:12.1f}" for v in columns)
              + f"  {time.time() - start:7.0f}", flush=True)
        with open(log_path, "a") as log:
            log.write(f"{epoch},{np.mean(train_losses):.4f},{val['loss']:.4f}," + ",".join(f"{v:.2f}" for v in columns)
                      + f",{time.time() - start:.0f}\n")

        model.save_checkpoint(os.path.join(run_dir, "last.pt"), net, epoch, val_metrics)
        #Select on score_pct, not val loss (rises while the scan gets better) and not range error
        #(only counts reported directions, so a net that reports almost nothing would win).
        if val_metrics["score_pct"] > best_score:
            best_score, epochs_without_improvement = val_metrics["score_pct"], 0
            model.save_checkpoint(os.path.join(run_dir, "best.pt"), net, epoch, val_metrics)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOP_PATIENCE:
                print(f"Stopping early: no improvement for {config.EARLY_STOP_PATIENCE} epochs")
                break

    print(f"Best validation score: {best_score:.1f}%. Next: python 4_evaluate.py {run_dir}")


if __name__ == "__main__":
    main()

#Step 3: train the U-Net on TRAIN_LOCATIONS, validate on VAL_LOCATIONS after every epoch.
#Writes RUNS_DIR/<timestamp>/: config.py copy, log.csv, best.pt (lowest val loss), last.pt.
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
        log.write("epoch,train_loss,val_loss,val_range_error_cm,val_missed_obstacle_pct,seconds\n")
    print(f"Run folder: {run_dir}")
    print("epoch  train_loss  val_loss  val_range_error_cm  val_missed_obstacle_%  seconds")

    best_loss, epochs_without_improvement = float("inf"), 0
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
        values = (epoch, np.mean(train_losses), val["loss"], val_metrics["range_error_cm"],
                  val_metrics["missed_obstacle_pct"], time.time() - start)
        print("{:5d}  {:10.4f}  {:8.4f}  {:18.2f}  {:21.2f}  {:7.0f}".format(*values))
        with open(log_path, "a") as log:
            log.write("{},{:.4f},{:.4f},{:.2f},{:.2f},{:.0f}\n".format(*values))

        model.save_checkpoint(os.path.join(run_dir, "last.pt"), net, epoch, val_metrics)
        #Select on val loss, not range error: range error only counts reported directions,
        #so a net that reports almost nothing would win.
        if val["loss"] < best_loss:
            best_loss, epochs_without_improvement = val["loss"], 0
            model.save_checkpoint(os.path.join(run_dir, "best.pt"), net, epoch, val_metrics)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.EARLY_STOP_PATIENCE:
                print(f"Stopping early: no improvement for {config.EARLY_STOP_PATIENCE} epochs")
                break

    print(f"Best validation loss: {best_loss:.4f}. Next: python 4_evaluate.py {run_dir}")


if __name__ == "__main__":
    main()

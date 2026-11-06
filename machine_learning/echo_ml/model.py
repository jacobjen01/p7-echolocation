#U-Net, loss, and helpers to run, save and load it (steps 3, 4, 5).
#Output per direction: 513 logits (raw scores), 512 range bins + 1 "nothing within range".
#Classification, not regression: a wall at 1.2 m and its ghost at 2.4 m stay two
#candidates instead of averaging to 1.8 m, and the spread gives sigma.
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import config
from echo_ml import postprocess


def double_conv(c_in, c_out):
    #Two (3x3 conv, BatchNorm, ReLU) blocks, keeps the image size. No conv bias: BatchNorm removes it anyway.
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    #Encoder halves the image per stage, decoder doubles it back. Skip connections copy each
    #encoder output to the matching decoder stage so exact ranges survive the small bottleneck.
    #4 stages: a bottleneck cell sees about 1.4 m of range, enough for a wall and its 2x ghost.

    def __init__(self, base_channels=config.BASE_CHANNELS, n_stages=config.N_STAGES, in_channels=config.N_INPUT_CHANNELS):
        super().__init__()
        self.in_channels = in_channels
        assert config.N_DIRECTIONS % 2**n_stages == 0, "N_DIRECTIONS must be divisible by 2^N_STAGES"
        assert config.N_RANGE_BINS % 2**n_stages == 0, "N_RANGE_BINS must be divisible by 2^N_STAGES"
        channels = [base_channels * 2**i for i in range(n_stages)]  #16, 32, 64, 128

        self.encoder = nn.ModuleList()
        c_in = in_channels  #1 echo image, or 7 per-mic channels
        for c in channels:
            self.encoder.append(double_conv(c_in, c))
            c_in = c
        self.pool = nn.MaxPool2d(2)  #halves both axes
        self.bottleneck = double_conv(channels[-1], 2 * channels[-1])  #256 channels
        #2x2 transposed conv with stride 2 doubles the size
        self.upsample = nn.ModuleList(nn.ConvTranspose2d(2 * c, c, kernel_size=2, stride=2)
                                      for c in reversed(channels))
        self.decoder = nn.ModuleList(double_conv(2 * c, c) for c in reversed(channels))  #2c = upsampled + skip
        self.range_head = nn.Conv2d(base_channels, 1, kernel_size=1)
        self.nothing_head = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, image):
        #image [batch, N_INPUT_CHANNELS, 64, 512] -> logits [batch, 64, 513]
        x = image
        skips = []
        for stage in self.encoder:
            x = stage(x)  #first stage: (batch, 16, 64, 512)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)  #(batch, 256, 4, 32)
        for upsample, stage, skip in zip(self.upsample, self.decoder, reversed(skips)):
            x = stage(torch.cat([upsample(x), skip], dim=1))
        range_logits = self.range_head(x)[:, 0]  #(batch, 64, 512)
        nothing_logit = self.nothing_head(x.mean(dim=3, keepdim=True))[:, 0]  #(batch, 64, 1), "nothing" is per direction
        return torch.cat([range_logits, nothing_logit], dim=2)  #(batch, 64, 513)


def soft_targets(target_bin):
    #target_bin [batch, 64] -> probabilities [batch, 64, 513]: Gaussian around the true bin, or all on "nothing"
    bins = torch.arange(config.N_RANGE_BINS, device=target_bin.device)
    gaussian = torch.exp(-0.5 * ((bins - target_bin[..., None]) / config.TARGET_SIGMA_BINS) ** 2)  #(batch, 64, 512)
    gaussian = gaussian / gaussian.sum(dim=-1, keepdim=True)
    nothing = (target_bin == config.NOTHING_CLASS)[..., None]  #(batch, 64, 1)
    return torch.cat([torch.where(nothing, 0.0, gaussian), nothing.float()], dim=-1)


def masked_soft_cross_entropy(logits, target_bin, mask):
    #Cross-entropy (small when confident and right, large when confident and wrong),
    #averaged over directions where mask is True. 0, not NaN, if none are.
    per_direction = -(soft_targets(target_bin) * F.log_softmax(logits, dim=-1)).sum(dim=-1)  #(batch, 64)
    weight = mask.float()
    return (per_direction * weight).sum() / weight.sum().clamp(min=1)


@torch.no_grad()
def predict(net, loader, device):
    #Run net over a loader -> dict of numpy arrays [N, 64]: range_m, valid, target_bin, mask; plus mean loss.
    net.eval()  #BatchNorm uses stored statistics
    losses, out = [], {"range_m": [], "valid": [], "target_bin": [], "mask": []}
    for image, target_bin, mask in loader:
        logits = net(image.to(device))
        losses.append(masked_soft_cross_entropy(logits, target_bin.to(device), mask.to(device)).item())
        range_m, _, valid = postprocess.logits_to_scan(
            logits, config.RANGE_MIN_M, config.RANGE_MAX_M, config.SIGMA_REJECT_M)
        for key, value in zip(out, (range_m, valid, target_bin, mask)):
            out[key].append(value.cpu().numpy())
    out = {key: np.concatenate(value) for key, value in out.items()}
    out["loss"] = float(np.mean(losses))
    return out


def choose_device():
    #NVIDIA GPU, Apple GPU, or CPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path, net, epoch, val_metrics):
    #Weights plus what load_run needs to rebuild the network
    torch.save({"model": net.state_dict(), "epoch": epoch, "val_metrics": val_metrics,
                "base_channels": config.BASE_CHANNELS, "n_stages": config.N_STAGES}, path)


def load_run(run_dir=None, device="cpu"):
    #Load <run_dir>/best.pt (newest run if None) -> (run_dir, net in eval mode, checkpoint)
    if run_dir is None:
        runs = sorted(glob.glob(os.path.join(config.RUNS_DIR, "*", "best.pt")))  #timestamp names: newest last
        if not runs:
            raise SystemExit(f"No trained run in {config.RUNS_DIR}. Run 3_train.py first.")
        run_dir = os.path.dirname(runs[-1])
    checkpoint = torch.load(os.path.join(run_dir, "best.pt"), map_location=device)
    in_channels = checkpoint["model"]["encoder.0.0.weight"].shape[1]  #older runs: 1
    if in_channels != config.N_INPUT_CHANNELS:
        raise SystemExit(f"{run_dir} was trained on {in_channels} input channel(s), config.INPUT_MODE gives "
                         f"{config.N_INPUT_CHANNELS}. Set INPUT_MODE to match the run.")
    net = UNet(checkpoint["base_channels"], checkpoint["n_stages"], in_channels).to(device)
    net.load_state_dict(checkpoint["model"])
    return run_dir, net.eval(), checkpoint

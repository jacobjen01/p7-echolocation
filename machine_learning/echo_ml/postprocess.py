#Logits -> scan (range, sigma, valid per direction). Used by steps 3-4 and copied as-is
#by the ROS node: plain torch, no config import. The node takes the settings from the step 5 JSON.
import torch


def logits_to_scan(logits, range_min_m, range_max_m, sigma_reject_m, sigma_reject_per_m=0.0):
    #logits [batch, dirs, bins + 1] (last = nothing) -> range_m, sigma_m, valid, each [batch, dirs]
    #range_m: centre of the most probable range bin, m; inf when "nothing" (LaserScan convention)
    #"nothing" = P(nothing) > 0.5. Not argmax: a 99% sure but spread-out obstacle has every bin under 1%.
    #sigma_m: spread of the range-bin probabilities without "nothing", m; uncertainty for the Kalman filter
    #valid: False when "nothing" or sigma_m > sigma_reject_m + sigma_reject_per_m * range_m (far may wobble more)
    n_bins = logits.shape[-1] - 1
    bin_m = (range_max_m - range_min_m) / n_bins
    centres = range_min_m + bin_m * (torch.arange(n_bins, device=logits.device) + 0.5)  #(n_bins,)

    probs = torch.softmax(logits.float(), dim=-1)  #softmax: scores -> probabilities summing to 1
    nothing = probs[..., n_bins] > 0.5
    range_m = torch.where(nothing, torch.inf, centres[probs[..., :n_bins].argmax(dim=-1)])

    p = probs[..., :n_bins]
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-12)  #renormalise without "nothing", avoid 0 / 0
    mean = (p * centres).sum(dim=-1, keepdim=True)
    sigma_m = ((p * (centres - mean) ** 2).sum(dim=-1)).sqrt()

    valid = ~nothing & (sigma_m <= sigma_reject_m + sigma_reject_per_m * mean[..., 0])
    return range_m, sigma_m, valid

#Step 5: best.pt -> <run>/export/echo_unet.onnx (input "image" [1, N_PINGS_STACKED, 64, 512], output "logits"
#[1, 64, 513]) and echo_unet.json (grid settings, N_PINGS_STACKED, SIGMA_REJECT_M, SIGMA_REJECT_PER_M) for the ROS node.
#The node keeps the last N_PINGS_STACKED images, newest first.
#ONNX = standard network file format; the robot runs it with onnxruntime, without PyTorch.
#The node must refuse to run if the JSON grid differs from its echo_core, and turns logits into
#a scan with a copy of echo_ml/postprocess.py.
import argparse
import json
import os

import numpy as np
import torch

import config
from echo_ml import data, model

OPSET = 17  #ONNX operator set, onnxruntime 1.14 or newer
TOLERANCE = 1e-3  #largest allowed PyTorch vs ONNX difference


def main():
    parser = argparse.ArgumentParser(description="Step 5: export a trained run to ONNX.")
    parser.add_argument("run_dir", nargs="?", help="run folder (default: newest in config.RUNS_DIR)")
    args = parser.parse_args()
    try:
        import onnx
    except ImportError:
        raise SystemExit("Step 5 needs onnx: pip install onnx onnxruntime")
    run_dir, net, checkpoint = model.load_run(args.run_dir)  #eval mode: BatchNorm uses stored statistics
    n_pings = checkpoint.get("n_pings", 1)

    export_dir = os.path.join(run_dir, "export")
    os.makedirs(export_dir, exist_ok=True)
    onnx_path = os.path.join(export_dir, "echo_unet.onnx")
    example = torch.randn(1, n_pings, config.N_DIRECTIONS, config.N_RANGE_BINS)
    #shortcut: classic exporter (dynamo=False) prints a DeprecationWarning. When PyTorch drops it,
    #use dynamo=True and pip install onnxscript.
    torch.onnx.export(net, example, onnx_path, input_names=["image"], output_names=["logits"],
                      opset_version=OPSET, dynamo=False)
    onnx.checker.check_model(onnx.load(onnx_path))
    print(f"Saved {onnx_path}")

    settings = {name: getattr(config, name) for name in data.GRID_NAMES + ["SIGMA_REJECT_M", "SIGMA_REJECT_PER_M"]}
    settings["N_PINGS_STACKED"] = n_pings  #network input images (2 x pings - 1 for MOTION 2)
    settings["MOTION"] = config.MOTION  #the robot node moves the older pings with /odom as in training
    json_path = os.path.join(export_dir, "echo_unet.json")
    with open(json_path, "w") as f:
        json.dump(settings, f, indent=2)
    print(f"Saved {json_path}")

    try:
        import onnxruntime
    except ImportError:
        print("onnxruntime is not installed, skipping the output check (pip install onnxruntime)")
        return
    session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"image": example.numpy()})[0]
    with torch.no_grad():
        difference = np.abs(onnx_logits - net(example).numpy()).max()
    if difference > TOLERANCE:
        raise SystemExit(f"ONNX output differs from PyTorch by {difference:.2e} (allowed {TOLERANCE})")
    print(f"onnxruntime check passed: largest difference {difference:.2e}")


if __name__ == "__main__":
    main()

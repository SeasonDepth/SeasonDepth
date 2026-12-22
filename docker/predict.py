"""Run one published KITTI-pretrained depth network on a folder of images (inference only).

Each prediction is written as a 16-bit PNG at the network's output resolution, scaled per
image to the full 16-bit range.  The scale has no effect on the metrics: evaluation.py
aligns mean and variance of every prediction with the ground truth.
"""
import argparse
import hashlib
import os
import sys
import time
import zipfile
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import requests
import torch
from PIL import Image

MODELS_ROOT = os.environ.get("MODELS_ROOT", "/opt/models")
WEIGHTS = {
    "monodepth2": ("https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono%2Bstereo_640x192.zip",
                   "67663e20c91406dd4cf7e18727e68448463cf27220ae2fc9eb12e4f1439ddb52"),
    "megadepth": ("https://www.cs.cornell.edu/projects/megadepth/dataset/models/best_generalization_net_G.pth",
                  "54cfe4b5fc7b2763aae047a8477cad5d23e3ab9230d64b088c879a69ea4b6e59"),
    "packnet": ("https://tri-ml-public.s3.amazonaws.com/github/packnet-sfm/models/ResNet18_MR_selfsup_K.ckpt",
                "b860e73de45b612c4bcd5e328c424ea4e1d6c0b4c3b31c619a2b46637074a5a4"),
    "bts": ("https://bts-github-models-bucket.s3.ap-northeast-2.amazonaws.com/bts_eigen_v2_pytorch_densenet161.zip",
            "b699625ff312203543ab4e859e9e0652e9b516156f7b6084952b7083d079b876"),
}
BATCH = {"monodepth2": 16, "megadepth": 8, "packnet": 16, "bts": 2}


def get_weights(name, folder):
    """Download the authors' weights once and check them."""
    url, digest = WEIGHTS[name]
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name + os.path.splitext(url)[1])
    if not os.path.exists(path):
        print(f"[weights] {url}", flush=True)
        with requests.get(url, stream=True, timeout=120) as reply:
            reply.raise_for_status()
            with open(path + ".part", "wb") as handle:
                for block in reply.iter_content(1 << 20):
                    handle.write(block)
        os.replace(path + ".part", path)
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != digest:
        raise ValueError(f"{path}: unexpected sha256 {sha.hexdigest()}")
    if path.endswith(".zip"):
        target = path[:-4]
        if not os.path.isdir(target):
            with zipfile.ZipFile(path) as archive:
                archive.extractall(target)
        return target
    return path


def load(path, device, weights_only=True):
    return torch.load(path, map_location=device, weights_only=weights_only)


def monodepth2(weights, device):
    """Same steps as monodepth2/test_simple.py; returns depth and scaled disparity."""
    sys.path.insert(0, os.path.join(MODELS_ROOT, "monodepth2"))
    import networks
    from layers import disp_to_depth
    encoder = networks.ResnetEncoder(18, False)
    state = load(os.path.join(weights, "encoder.pth"), device)
    size = (state["width"], state["height"])
    encoder.load_state_dict({k: v for k, v in state.items() if k in encoder.state_dict()})
    decoder = networks.DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(4))
    decoder.load_state_dict(load(os.path.join(weights, "depth.pth"), device))
    encoder.to(device).eval()
    decoder.to(device).eval()

    def run(batch):
        disparity, depth = disp_to_depth(decoder(encoder(batch))[("disp", 0)], 0.1, 100)
        return depth, disparity
    return run, size, Image.LANCZOS


def packnet(weights, device):
    """packnet-sfm DepthResNet (ResNet18, 640x192); the network returns inverse depth."""
    sys.path.insert(0, os.path.join(MODELS_ROOT, "packnet"))
    from packnet_sfm.networks.depth.DepthResNet import DepthResNet
    net = DepthResNet(version="18")
    prefix = "model.depth_net."
    # The checkpoint also holds a yacs configuration, so the restricted loader refuses it;
    # get_weights() has checked its sha256.
    state = load(weights, device, weights_only=False)["state_dict"]
    net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    net.to(device).eval()

    def run(batch):
        inverse = net(batch)["inv_depths"]
        return 1.0 / inverse.clamp(min=1e-6), inverse
    return run, (640, 192), Image.LANCZOS


def megadepth(weights, device):
    """MegaDepth demo.py: 512x384 input, the network returns log depth."""
    sys.path.insert(0, os.path.join(MODELS_ROOT, "megadepth"))
    from pytorch_DIW_scratch import pytorch_DIW_scratch as net
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in load(weights, device).items()})
    net.to(device).eval()

    def run(batch):
        log_depth = net(batch)
        return torch.exp(log_depth), torch.exp(-log_depth)
    return run, (512, 384), Image.BILINEAR


def bts(weights, device):
    """BTS DenseNet161 (Eigen split) at the full image size; the KITTI crop does not fit 1024x768."""
    sys.path.insert(0, os.path.join(MODELS_ROOT, "bts", "pytorch"))
    import torchvision.models as zoo
    original = zoo.densenet161
    zoo.densenet161 = lambda pretrained=True: original(weights=None)  # ImageNet weights not needed
    from bts import BtsModel
    net = BtsModel(Namespace(encoder="densenet161_bts", bts_size=512, max_depth=80, dataset="kitti"))
    path = [os.path.join(d, f) for d, _, names in os.walk(weights) for f in names
            if f.startswith("model") and not f.endswith(".py")][0]
    state = load(path, device)["model"]
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in state.items()})
    net.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def run(batch):
        # The focal length only scales the output; 715.0873 makes that factor 1.
        focal = torch.full((batch.shape[0],), 715.0873, device=device)
        depth = net((batch - mean) / std, focal)[-1]
        return depth, 1.0 / depth.clamp(min=1e-3)
    return run, (1024, 768), Image.BILINEAR


BUILDERS = {"monodepth2": monodepth2, "megadepth": megadepth, "packnet": packnet, "bts": bts}


def save(path, array):
    scaled = np.clip(np.rint(array * (65535.0 / array.max())), 1, 65535).astype(np.uint16)
    if not cv2.imwrite(path, scaled, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


def predict(name, images, out, weights_folder, disparity_out=None):
    """Predict all images; depth goes to out/all, optionally disparity to disparity_out/all."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run, size, resample = BUILDERS[name](get_weights(name, weights_folder), device)
    files = sorted(os.listdir(images))
    targets = [os.path.join(t, "all") for t in (out, disparity_out) if t]
    for target in targets:
        os.makedirs(target, exist_ok=True)

    def read(filename):
        image = Image.open(os.path.join(images, filename)).convert("RGB")
        if image.size != size:
            image = image.resize(size, resample)
        return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0

    start = time.time()
    with ThreadPoolExecutor(3) as pool, torch.inference_mode():
        writes = []
        for i in range(0, len(files), BATCH[name]):
            chunk = files[i:i + BATCH[name]]
            batch = torch.from_numpy(np.stack(list(pool.map(read, chunk)))).to(device)
            maps = [m[:, 0].float().cpu().numpy() for m in run(batch)[:len(targets)]]
            for write in writes:
                write.result()
            writes = [pool.submit(save, os.path.join(target, os.path.splitext(f)[0] + ".png"), values[j])
                      for target, values in zip(targets, maps) for j, f in enumerate(chunk)]
        for write in writes:
            write.result()
    print(f"[predict] {name}: {len(files)} images on {device} in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(BUILDERS), required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--disparity-out")
    options = parser.parse_args()
    predict(options.model, options.images, options.out, options.weights, options.disparity_out)

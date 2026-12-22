# SeasonDepth (IROS 2023): evaluate KITTI-pretrained depth networks on the SeasonDepth
# validation set with the unmodified eval_code/evaluation.py.  Inference only, no training.
#
# Build:
#   docker build -t osrr/seasondepth__seasondepth:demo .
#
# Demo (Monodepth2 on every 50th validation image, about 220 MB of images + 100 MB of weights):
#   docker run --rm --gpus all osrr/seasondepth__seasondepth:demo
#   (without a GPU: leave out "--gpus all")
#
# Full validation set (17k images, 10.8 GB from figshare) and four networks:
#   mkdir -p data && chmod a+w data
#   docker run --rm --gpus all -v "$PWD/data:/data" -e DATA_DIR=/data \
#     osrr/seasondepth__seasondepth:demo \
#     python docker/run_demo.py --every 1 --models monodepth2 megadepth packnet bts
#
# The images are CC BY-NC-SA 4.0; the network weights keep the licences of their authors.
FROM python:3.10-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "numpy==1.26.4" "opencv-python-headless==4.9.0.80" "pillow==10.4.0" \
        "xlwt==1.3.0" "xlrd==2.0.1" "tqdm==4.66.4" "requests==2.32.3"
# PyPI stays the main index: the PyTorch index alone cannot provide the build tools of the dependencies
RUN pip install --no-cache-dir "torch==2.1.2+cu118" "torchvision==0.16.2+cu118" \
        --extra-index-url https://download.pytorch.org/whl/cu118

# Network definitions of the evaluated methods, pinned
RUN set -e; mkdir -p /opt/models; cd /opt/models; \
    fetch() { git init -q "$2"; git -C "$2" fetch -q --depth 1 "https://github.com/$1" "$3"; \
              git -C "$2" checkout -q FETCH_HEAD; }; \
    fetch nianticlabs/monodepth2 monodepth2 19e16e1c29e103a5a7c6e2f20dc9ac33210aa396; \
    fetch zl548/MegaDepth megadepth 25e8b9fbc02a8922b07ed192a8902d82e370f632; \
    fetch cleinc/bts bts 5e3406b35d1497b2e55d2dd600524d1f4efacaed; \
    fetch TRI-ML/packnet-sfm packnet de53b310533ff6b01eaa23a8ba5ac01bac5587b1

# Needed to read the PackNet-SfM checkpoint
RUN pip install --no-cache-dir "yacs==0.1.8"

WORKDIR /opt/SeasonDepth
COPY . .

RUN useradd -m demo
USER demo
CMD ["python", "docker/run_demo.py"]

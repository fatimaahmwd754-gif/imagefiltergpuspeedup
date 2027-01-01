# -*- coding: utf-8 -*-
"""
Extra experiments for the GPU vs CPU filtering paper (Tesla T4 / Google Colab).

Experiment A - predictive test of the per-pixel cost model on NEW filters
    (not used to build the model): Gaussian 15x15 (2D and separable) and Median 5x5.
    For each case we measure T_CPU, T_GPU, T_Transfer, T_Total (pageable and pinned),
    then compare the model prediction  T_CPU / (T_GPU + T_Transfer)  with the
    measured  T_CPU / T_Total.

Experiment B - filter chain on the GPU (Gaussian 5x5 -> Sobel -> FFT high-pass):
    (1) chained: one H2D, three filters on the GPU, one D2H
    (2) separate: each filter with its own H2D/D2H round trip
    The model predicts the chained time as  sum(T_GPU_i) + one T_Transfer.

Same protocol as the paper: 5 warm-up + 50 timed iterations, median per run.
Run this script 3 times in 3 separate Colab sessions (Runtime > Disconnect and
delete runtime between runs) with RUN_ID = 1, 2, 3, then send the three folders.
"""
import csv, platform, time
from pathlib import Path

import cv2
import numpy as np
import scipy
import scipy.fft
import torch
import torch.nn.functional as F

RUN_ID = 1          # <-- change to 2 and 3 in the next sessions
RUNS, WARMUP = 50, 5
SIZES = [(240, 320), (512, 512), (1024, 1024)]   # (H, W)

assert torch.cuda.is_available(), "CUDA is not available - select a T4 GPU runtime"
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = False
OUT = Path(f"results_extra_run{RUN_ID}")
OUT.mkdir(exist_ok=True)


# ----------------------------------------------------------------- images
def make_image(H, W):
    rng = np.random.default_rng(42)
    return (rng.integers(0, 256, (H, W), dtype=np.uint8).astype(np.float32) / 255.0)


# ----------------------------------------------------------------- kernels
def gauss_kernels(ksize, sigma):
    ax = torch.arange(ksize, dtype=torch.float32, device=dev) - (ksize - 1) / 2
    k = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    return torch.outer(k, k).view(1, 1, ksize, ksize), k.view(1, 1, 1, ksize), k.view(1, 1, ksize, 1)

G5_2D, G5_X, G5_Y = gauss_kernels(5, 1.0)
G15_2D, G15_X, G15_Y = gauss_kernels(15, 3.0)
SOB_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=dev).view(1, 1, 3, 3)
SOB_Y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=dev).view(1, 1, 3, 3)


# ----------------------------------------------------------------- CPU filters
def g5_cpu(x):   return cv2.GaussianBlur(x, (5, 5), 1.0, sigmaY=1.0)
def g15_cpu(x):  return cv2.GaussianBlur(x, (15, 15), 3.0, sigmaY=3.0)
def med5_cpu(x): return cv2.medianBlur(x, 5)          # float32 supports ksize 3 and 5
def sobel_cpu(x):
    return cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3))
def fft_cpu(x, r=30):
    H, W = x.shape
    f = scipy.fft.fftshift(scipy.fft.fft2(x))
    y, xx = np.ogrid[:H, :W]
    mask = ((xx - W // 2) ** 2 + (y - H // 2) ** 2) > r ** 2
    return np.abs(scipy.fft.ifft2(scipy.fft.ifftshift(f * mask))).astype(np.float32)
def chain_cpu(x): return fft_cpu(sobel_cpu(g5_cpu(x)))


# ----------------------------------------------------------------- GPU filters (input: 1x1xHxW)
def g5_gpu(t):      return F.conv2d(t, G5_2D, padding=2)
def g15_2d_gpu(t):  return F.conv2d(t, G15_2D, padding=7)
def g15_sep_gpu(t): return F.conv2d(F.conv2d(t, G15_X, padding=(0, 7)), G15_Y, padding=(7, 0))
def med5_gpu(t):
    _, _, H, W = t.shape
    p = F.pad(t, (2, 2, 2, 2), mode="replicate")      # cv2.medianBlur replicates borders
    return F.unfold(p, 5).median(dim=1).values.view(1, 1, H, W)
def sobel_gpu(t):
    gx, gy = F.conv2d(t, SOB_X, padding=1), F.conv2d(t, SOB_Y, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)
def fft_gpu(t, r=30):
    _, _, H, W = t.shape
    f = torch.fft.fftshift(torch.fft.fft2(t))
    y = torch.arange(H, device=t.device).view(-1, 1)
    x = torch.arange(W, device=t.device).view(1, -1)
    mask = ((x - W // 2) ** 2 + (y - H // 2) ** 2) > r ** 2
    return torch.abs(torch.fft.ifft2(torch.fft.ifftshift(f * mask)))
def chain_gpu(t): return fft_gpu(sobel_gpu(g5_gpu(t)))


# ----------------------------------------------------------------- timing helpers
def timed(fn, runs=RUNS, warmup=WARMUP, gpu=True):
    """Median time in ms of fn() over `runs` iterations (each iteration synchronised)."""
    for _ in range(warmup):
        fn()
    if gpu: torch.cuda.synchronize()
    ts = []
    for _ in range(runs):
        if gpu: torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if gpu: torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), float(np.std(ts))


def measure_case(cpu_fn, gpu_fn, img):
    H, W = img.shape
    t_cpu, s_cpu = timed(lambda: cpu_fn(img), gpu=False)

    x_dev = torch.from_numpy(img).view(1, 1, H, W).to(dev)
    t_gpu, s_gpu = timed(lambda: gpu_fn(x_dev))

    # pageable host memory
    def rt_pageable():
        t = torch.from_numpy(img).view(1, 1, H, W).to(dev)
        _ = t.cpu()
    def total_pageable():
        t = torch.from_numpy(img).view(1, 1, H, W).to(dev)
        _ = gpu_fn(t).cpu()
    t_tr, _ = timed(rt_pageable)
    t_tot, s_tot = timed(total_pageable)

    # pinned host memory (buffers allocated once, outside the timed region)
    h_in = torch.from_numpy(img).view(1, 1, H, W).pin_memory()
    h_out = torch.empty((1, 1, H, W), dtype=torch.float32).pin_memory()
    def rt_pinned():
        t = h_in.to(dev, non_blocking=True)
        h_out.copy_(t, non_blocking=True)
    def total_pinned():
        t = h_in.to(dev, non_blocking=True)
        h_out.copy_(gpu_fn(t), non_blocking=True)
    t_trp, _ = timed(rt_pinned)
    t_totp, _ = timed(total_pinned)

    return dict(T_CPU_ms=t_cpu, T_CPU_std=s_cpu, T_GPU_ms=t_gpu, T_GPU_std=s_gpu,
                T_Transfer_ms=t_tr, T_Total_ms=t_tot, T_Total_std=s_tot,
                T_Transfer_pinned_ms=t_trp, T_Total_pinned_ms=t_totp,
                SU=t_cpu / t_gpu,
                SU_total=t_cpu / t_tot, SU_total_pred=t_cpu / (t_gpu + t_tr),
                SU_pinned=t_cpu / t_totp, SU_pinned_pred=t_cpu / (t_gpu + t_trp))


def max_inner_err(a, b, m=8):
    return float(np.abs(a[m:-m, m:-m] - b[m:-m, m:-m]).max())


# ----------------------------------------------------------------- Experiment A
A_FILTERS = [
    ("Gaussian15-2D", g15_cpu, g15_2d_gpu),
    ("Gaussian15-Separable", g15_cpu, g15_sep_gpu),
    ("Median5", med5_cpu, med5_gpu),
]
rows_a = []
for H, W in SIZES:
    img = make_image(H, W)
    x_dev = torch.from_numpy(img).view(1, 1, H, W).to(dev)
    for name, cf, gf in A_FILTERS:
        r = measure_case(cf, gf, img)
        err = max_inner_err(cf(img), gf(x_dev).squeeze().cpu().numpy())
        rows_a.append({"filter": name, "size": f"{W}x{H}", **r, "MaxErr_inner": err})
        print(f"[A] {name:22s} {W}x{H:<5d} SU={r['SU']:6.2f} SU_tot={r['SU_total']:5.2f} "
              f"(pred {r['SU_total_pred']:5.2f})  SU_pin={r['SU_pinned']:5.2f} (pred {r['SU_pinned_pred']:5.2f})  err={err:.1e}")

# ----------------------------------------------------------------- Experiment B
rows_b = []
for H, W in SIZES:
    img = make_image(H, W)
    x_dev = torch.from_numpy(img).view(1, 1, H, W).to(dev)
    r = measure_case(chain_cpu, chain_gpu, img)

    # each filter separately, with its own round trip (pageable), measured directly
    def separate():
        t = torch.from_numpy(img).view(1, 1, H, W)
        for f in (g5_gpu, sobel_gpu, fft_gpu):
            t = f(t.to(dev)).cpu()
    t_sep, _ = timed(separate)
    # model predictions
    gpu_parts = sum(timed(lambda f=f: f(x_dev))[0] for f in (g5_gpu, sobel_gpu, fft_gpu))
    pred_chain = gpu_parts + r["T_Transfer_ms"]
    pred_sep = gpu_parts + 3 * r["T_Transfer_ms"]
    err = max_inner_err(chain_cpu(img), chain_gpu(x_dev).squeeze().cpu().numpy())
    rows_b.append({"size": f"{W}x{H}", **r, "T_Separate_ms": t_sep,
                   "SU_separate": r["T_CPU_ms"] / t_sep,
                   "T_Chain_pred_ms": pred_chain, "T_Separate_pred_ms": pred_sep,
                   "Chain_gain": t_sep / r["T_Total_ms"], "MaxErr_inner": err})
    print(f"[B] chain {W}x{H:<5d} T_CPU={r['T_CPU_ms']:.3f} chained={r['T_Total_ms']:.3f} "
          f"(pred {pred_chain:.3f}) separate={t_sep:.3f} (pred {pred_sep:.3f}) "
          f"SU_chain={r['SU_total']:.2f} SU_sep={r['T_CPU_ms']/t_sep:.2f} SU_chain_pin={r['SU_pinned']:.2f}")

# ----------------------------------------------------------------- save
def save(rows, name):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

save(rows_a, "expA_new_filters.csv")
save(rows_b, "expB_chain.csv")
with open(OUT / "env_info.txt", "w") as f:
    f.write(f"GPU: {torch.cuda.get_device_name(0)}\nCUDA (PyTorch build): {torch.version.cuda}\n"
            f"PyTorch: {torch.__version__}\nOpenCV: {cv2.__version__}\nNumPy: {np.__version__}\n"
            f"SciPy: {scipy.__version__}\nPython: {platform.python_version()}\n"
            f"CPU: {platform.processor() or 'see /proc/cpuinfo'}\nRuns per case: {RUNS}\nWarmup runs: {WARMUP}\n")
print(f"\nSaved to {OUT}/ - download the folder (zip) after each run.")

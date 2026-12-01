"""
Run the RePaint sticker-removal demo on your own computer (no Colab needed).

Needs three files from the Colab run (Google Drive > MyDrive > repaint_color):
    checkpoints/ddpm_color.pt
    checkpoints/classifier_color.pt
    data/products_64.pt
Put them in one folder (default: ./demo_files) or pass --files PATH.

    pip install torch torchvision gradio opencv-python-headless lpips scikit-image pandas tqdm matplotlib
    python demo/demo_local.py

The code below is copied from the colour notebook (sections 3 to 9 and 13), so the
results match the notebook.
"""
import os, sys, time, math, random, copy, argparse
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # let the Mac GPU hand off any op it lacks
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm
import cv2
import lpips
from skimage.metrics import structural_similarity as ssim_fn

parser = argparse.ArgumentParser()
parser.add_argument("--files", default="demo_files", help="folder with ddpm_color.pt, classifier_color.pt, products_64.pt")
parser.add_argument("--share", action="store_true", help="also create a public gradio link")
parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="force a device (default: best one found)")
parser.add_argument("--check", action="store_true",
                    help="run a short self-test with the real files, save check.png, and exit without starting the app")
args = parser.parse_args()

if args.device != "auto":
    device = torch.device(args.device)
elif torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
USE_AMP = device.type == "cuda"
print("Using device:", device)

IMG = 64
N_CLASSES = 10
R_BEST, J_BEST = 3, 5
T = 1000

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ---- data: same fixed 90/10 split as the notebook ----
data = torch.load(os.path.join(args.files, "products_64.pt"))
classes = data["classes"]
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(data["labels"]), generator=g)
n_test = len(perm) // 10
test_u8, test_y = data["images"][perm[:n_test]], data["labels"][perm[:n_test]]
print(len(test_u8), "test images")

def to_float(u8):
    return u8.float() / 127.5 - 1

def show_rgb(ax, x):
    ax.imshow(((x.detach().cpu().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy())
    ax.set_xticks([]); ax.set_yticks([])


# ---- masks (notebook section 3) ----

def create_rectangle_mask(h=IMG, w=IMG):
    mask = np.zeros((h, w), dtype=np.float32)
    x1, y1 = random.randint(6, 28), random.randint(6, 28)
    x2 = min(x1 + random.randint(14, 28), w)
    y2 = min(y1 + random.randint(14, 28), h)
    mask[y1:y2, x1:x2] = 1.0
    return mask

def create_irregular_mask(h=IMG, w=IMG):
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (random.randint(18, 46), random.randint(18, 46)), random.randint(9, 18), 1, -1)
    for _ in range(3):
        cv2.circle(mask, (random.randint(0, w - 1), random.randint(0, h - 1)), random.randint(4, 11), 1, -1)
    return mask.astype(np.float32)

def create_thin_mask(h=IMG, w=IMG):
    mask = np.zeros((h, w), dtype=np.uint8)
    for thick in [random.randint(2, 4), 2]:
        p1 = (random.randint(4, 18), random.randint(9, 55))
        p2 = (random.randint(41, 58), random.randint(9, 55))
        cv2.line(mask, p1, p2, 1, thickness=thick)
    return mask.astype(np.float32)

def create_square_mask(size, h=IMG, w=IMG):
    mask = np.zeros((h, w), dtype=np.float32)
    y1, x1 = random.randint(0, h - size), random.randint(0, w - size)
    mask[y1:y1 + size, x1:x1 + size] = 1.0
    return mask

MASK_FUNCS = {"rectangle": create_rectangle_mask, "irregular": create_irregular_mask, "thin": create_thin_mask}

def make_mask_batch(n, shape="rectangle"):
    return torch.from_numpy(np.stack([MASK_FUNCS[shape]() for _ in range(n)])).unsqueeze(1)

def apply_mask_batch(images, masks, fill=-1.0):
    return images * (1 - masks) + fill * masks

# ---- U-Net (section 4) ----

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=1)

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class SelfAttention(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.attn = nn.MultiheadAttention(ch, heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)
        h, _ = self.attn(h, h, h)
        return x + h.transpose(1, 2).reshape(B, C, H, W)

class UNet(nn.Module):
    def __init__(self, in_ch=3, base=64, mults=(1, 2, 2, 4), attn_levels=(2, 3), time_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base),
            nn.Linear(base, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim),
        )
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base * m for m in mults]

        # going down, level i works at 64 / 2**i
        self.downs = nn.ModuleList()
        ch = base
        for i, c in enumerate(chs):
            self.downs.append(nn.ModuleList([
                ResBlock(ch, c, time_dim),
                SelfAttention(c) if i in attn_levels else nn.Identity(),
                nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity(),
            ]))
            ch = c

        self.mid1 = ResBlock(ch, ch, time_dim)
        self.mid_attn = SelfAttention(ch)
        self.mid2 = ResBlock(ch, ch, time_dim)

        # going up, each block also gets the skip connection from the same level
        self.ups = nn.ModuleList()
        for i in reversed(range(len(chs))):
            c = chs[i]
            self.ups.append(nn.ModuleList([
                ResBlock(ch + c, c, time_dim),
                SelfAttention(c) if i in attn_levels else nn.Identity(),
                nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity(),
            ]))
            ch = c

        self.out_norm = nn.GroupNorm(8, ch)
        self.out_conv = nn.Conv2d(ch, in_ch, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h = self.in_conv(x)
        skips = []
        for block, attn, down in self.downs:
            h = attn(block(h, t_emb))
            skips.append(h)
            h = down(h)
        h = self.mid2(self.mid_attn(self.mid1(h, t_emb)), t_emb)
        for block, attn, up in self.ups:
            h = attn(block(torch.cat([h, skips.pop()], dim=1), t_emb))
            h = up(h)
        return self.out_conv(F.silu(self.out_norm(h)))

# ---- DDPM (section 5) ----

betas = torch.linspace(1e-4, 0.02, T, device=device)
alphas = 1.0 - betas
alpha_bar = torch.cumprod(alphas, dim=0)
alpha_bar_prev = torch.cat([torch.ones(1, device=device), alpha_bar[:-1]])
sqrt_ab = alpha_bar.sqrt()
sqrt_1mab = (1.0 - alpha_bar).sqrt()
post_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
post_coef_x0 = betas * alpha_bar_prev.sqrt() / (1.0 - alpha_bar)
post_coef_xt = (1.0 - alpha_bar_prev) * alphas.sqrt() / (1.0 - alpha_bar)

def extract(a, t):
    return a[t].view(-1, 1, 1, 1)

def q_sample(x0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x0)
    return extract(sqrt_ab, t) * x0 + extract(sqrt_1mab, t) * noise

def ddpm_loss(model, x0):
    t = torch.randint(0, T, (x0.shape[0],), device=x0.device)
    noise = torch.randn_like(x0)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
        pred = model(q_sample(x0, t, noise), t)
    return F.mse_loss(pred.float(), noise)

@torch.no_grad()
def p_sample_step(model, x_t, t):
    t_batch = torch.full((x_t.shape[0],), t, device=x_t.device, dtype=torch.long)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
        eps = model(x_t, t_batch).float()
    x0_hat = ((x_t - sqrt_1mab[t] * eps) / sqrt_ab[t]).clamp(-1, 1)
    mean = post_coef_x0[t] * x0_hat + post_coef_xt[t] * x_t
    if t > 0:
        return mean + post_var[t].sqrt() * torch.randn_like(x_t)
    return mean

@torch.no_grad()
def sample(model, n=16, show_progress=True):
    model.eval()
    x = torch.randn(n, 3, IMG, IMG, device=device)
    steps = reversed(range(T))
    for t in (tqdm(steps, total=T, desc="sampling") if show_progress else steps):
        x = p_sample_step(model, x, t)
    return x

def show_grid(x, title="", ncols=8, save=None):
    x = x.detach().cpu()
    nrows = (len(x) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.3, nrows * 1.3 + 0.4))
    for i, ax in enumerate(np.array(axes).flat):
        if i < len(x):
            show_rgb(ax, x[i])
        else:
            ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()

# ---- RePaint (section 7) ----

# Order of timesteps RePaint visits.
# Going down one step = denoise. Going up one step = add noise back (that is the resampling).
# The last entry, -1, means the clean image.
# Every `jump` steps we climb back up `jump` steps and denoise again, resample - 1 extra times.
# resample=1 never climbs, so it is normal DDPM sampling plus the mask rule.
def repaint_schedule(jump=1, resample=1):
    # extra visits left at each jump point
    jumps = {j: resample - 1 for j in range(0, T - jump, jump)}
    t = T
    ts = []
    while t >= 1:
        t -= 1
        ts.append(t)                  # denoise down to t
        if jumps.get(t, 0) > 0:       # jump point with visits left
            jumps[t] -= 1
            for _ in range(jump):     # climb back up `jump` steps
                t += 1
                ts.append(t)
    ts.append(-1)
    return ts

# mask is 1 on hidden pixels. only the visible part of x0 is ever used
@torch.no_grad()
def repaint_chunk(model, x0, mask, jump, resample, show_progress):
    B = x0.shape[0]
    ts = repaint_schedule(jump, resample)
    pairs = list(zip(ts[:-1], ts[1:]))   # (step we are at, step we go to next)
    x = torch.randn_like(x0)             # start from pure noise
    for t_last, t_cur in (tqdm(pairs, desc=f"RePaint r={resample} j={jump}") if show_progress else pairs):
        if t_cur < t_last:
            # going down: the model denoises the whole image by one step
            x_unknown = p_sample_step(model, x, t_last)
            # known part: the real image noised to the same level (the clean image at the very end)
            if t_cur >= 0:
                x_known = q_sample(x0, torch.full((B,), t_cur, device=device, dtype=torch.long))
            else:
                x_known = x0
            # the key line: hidden pixels from the model, visible pixels from the real image
            x = mask * x_unknown + (1 - mask) * x_known
        else:
            # going up: add one step of noise back (resampling)
            x = alphas[t_cur].sqrt() * x + betas[t_cur].sqrt() * torch.randn_like(x)
    return x

# splits big batches into chunks so they fit in memory
def repaint(model, x0, mask, jump=1, resample=1, show_progress=True, chunk=150):
    model.eval()
    outs = []
    for i in range(0, len(x0), chunk):
        outs.append(repaint_chunk(model, x0[i:i + chunk].to(device), mask[i:i + chunk].to(device),
                                  jump, resample, show_progress).cpu())
    return torch.cat(outs)

# ---- classical baselines (section 8) ----

# opencv wants (H, W, 3) uint8
def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()

def from_uint8(a):
    return torch.from_numpy(a.astype(np.float32) / 255.0 * 2 - 1).permute(0, 3, 1, 2)

def classical_inpaint(images, masks, method="telea", radius=3):
    imgs = to_uint8(images)
    msk = (masks.cpu().numpy()[:, 0] > 0.5).astype(np.uint8)
    flag = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
    out = from_uint8(np.stack([cv2.inpaint(imgs[i], msk[i], radius, flag) for i in range(len(imgs))]))
    m, im = masks.cpu(), images.cpu()
    return m * out + (1 - m) * im

# average colour of the visible pixels, per channel
def mean_fill(images, masks):
    images, masks = images.cpu(), masks.cpu()
    vis_sum = (images * (1 - masks)).sum(dim=(2, 3), keepdim=True)
    vis_cnt = (1 - masks).sum(dim=(2, 3), keepdim=True)
    return images * (1 - masks) + (vis_sum / vis_cnt) * masks

# ---- classifier (section 8) ----

class SmallCNN(nn.Module):
    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                    nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 8 * 8, 128),
                                        nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))

@torch.no_grad()
def predict(clf, x, batch=500):
    clf.eval()
    return torch.cat([clf(x[i:i + batch].to(device)).argmax(1).cpu() for i in range(0, len(x), batch)])

def test_accuracy(clf):
    return (predict(clf, to_float(test_u8)) == test_y).float().mean().item()

# ---- metrics (section 9) ----

def to01(x):
    return (x.clamp(-1, 1) + 1) / 2

def masked_psnr(pred, target, masks):
    p, t, m = to01(pred.cpu()), to01(target.cpu()), masks.cpu()
    mse = (((p - t) ** 2) * m).sum(dim=(1, 2, 3)) / (3 * m.sum(dim=(1, 2, 3))).clamp(min=1)
    return 10 * torch.log10(1.0 / mse.clamp(min=1e-10))

def masked_ssim(pred, target, masks):
    p = to01(pred.cpu()).permute(0, 2, 3, 1).numpy()
    t = to01(target.cpu()).permute(0, 2, 3, 1).numpy()
    m = masks.cpu().numpy()[:, 0] > 0.5
    vals = []
    for i in range(len(p)):
        _, smap = ssim_fn(t[i], p[i], data_range=1.0, channel_axis=-1, full=True)
        vals.append(smap.mean(axis=-1)[m[i]].mean())
    return torch.tensor(vals)

lpips_fn = lpips.LPIPS(net="alex", spatial=True).to(device).eval()

@torch.no_grad()
def masked_lpips(pred, target, masks):
    d = torch.cat([lpips_fn(pred[i:i + 100].clamp(-1, 1).to(device), target[i:i + 100].to(device)).cpu()
                   for i in range(0, len(pred), 100)])
    m = masks.cpu()
    return (d * m).sum(dim=(1, 2, 3)) / m.sum(dim=(1, 2, 3)).clamp(min=1)

def timed(fn):
    if USE_AMP:
        torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    if USE_AMP:
        torch.cuda.synchronize()
    return out, time.time() - t0

def evaluate_method(name, pred, x, y, m, preds_clean, acc_m, seconds, **extra):
    preds = predict(clf, pred)
    acc = (preds == y).float().mean().item()
    acc_clean = (preds_clean == y).float().mean().item()
    denom = acc_clean - acc_m
    correct_clean = preds_clean == y
    changed = int(((preds != preds_clean) & correct_clean).sum())
    row = {"method": name, **extra, "n_images": len(x), "seconds_total": round(seconds, 2),
           "psnr_hidden": masked_psnr(pred, x, m).mean().item(),
           "ssim_hidden": masked_ssim(pred, x, m).mean().item(),
           "lpips_hidden": masked_lpips(pred, x, m).mean().item(),
           "acc_clean": acc_clean, "acc_masked": acc_m, "acc_inpainted": acc,
           "acc_recovery": (acc - acc_m) / denom if abs(denom) > 1e-9 else float("nan"),
           "n_correct_when_clean": int(correct_clean.sum()), "n_class_changed": changed,
           "class_change_rate": changed / max(int(correct_clean.sum()), 1)}
    return row, preds

# ---- load the trained models ----
ddpm_ckpt = torch.load(os.path.join(args.files, "ddpm_color.pt"), map_location="cpu", weights_only=False)
ema = UNet().to(device)
ema.load_state_dict(ddpm_ckpt["ema"])
ema.eval()
clf = SmallCNN().to(device)
clf.load_state_dict(torch.load(os.path.join(args.files, "classifier_color.pt"), map_location=device))
clf.eval()
print("models loaded")


# ---- self-test (python demo/demo_local.py --check) ----

def self_check():
    print("\n--- self-test on", device, "---")
    # 1. same weights and same input on the CPU and on the chosen device should agree
    xt, tt = torch.randn(4, 3, IMG, IMG), torch.tensor([10, 250, 600, 990])
    with torch.no_grad():
        on_cpu = copy.deepcopy(ema).cpu().eval()(xt, tt)
        on_dev = ema(xt.to(device), tt.to(device)).cpu()
    print("1. U-Net, largest difference CPU vs %s: %.2e (want below about 1e-3)" % (device, (on_cpu - on_dev).abs().max()))
    # 2. the classifier on the held-out split; the notebook printed 91.71%
    print("2. classifier test accuracy: %.2f%% (notebook: 91.71%%)" % (100 * test_accuracy(clf)))
    # 3. RePaint on a few test images, r = 1 like the demo default
    set_seed(1)
    x = to_float(test_u8[:6])
    m = make_mask_batch(6, "rectangle")
    dmg = apply_mask_batch(x, m)
    t0 = time.time()
    rp = repaint(ema, x, m, jump=J_BEST, resample=1, show_progress=False)
    secs = time.time() - t0
    ns, telea = classical_inpaint(dmg, m, "ns"), classical_inpaint(dmg, m, "telea")
    p_rp, p_ns = masked_psnr(rp, x, m), masked_psnr(ns, x, m)
    print("3. RePaint r=1 on 6 images: %.1fs, PSNR in hole %.2f dB vs Navier-Stokes %.2f dB, RePaint better on %d of 6"
          % (secs, p_rp.mean(), p_ns.mean(), int((p_rp > p_ns).sum())))
    print("   visible pixels unchanged: max change %.1e (want 0)" % ((1 - m) * (rp - x)).abs().max())
    fig, axes = plt.subplots(5, 6, figsize=(8, 7))
    for r, (name, imgs) in enumerate([("original", x), ("with sticker", dmg), ("Telea", telea), ("Navier-Stokes", ns), ("RePaint", rp)]):
        for i in range(6):
            show_rgb(axes[r, i], imgs[i])
        axes[r, 0].set_ylabel(name, fontsize=8)
    out = os.path.join(args.files, "check.png")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("   picture saved to", out, "(compare with figures/colour_qualitative_rectangle.png)")

if args.check:
    self_check()
    sys.exit(0)


# ---- the Gradio app (section 13) ----

import gradio as gr

SCALE = 5  # show the 64x64 images at 320x320

def big(img):
    a = (to01(img.squeeze(0).detach().cpu()) * 255).round().byte().permute(1, 2, 0).numpy()
    return cv2.resize(a, (IMG * SCALE, IMG * SCALE), interpolation=cv2.INTER_NEAREST)

def drawn_mask(editor_value):
    if not editor_value or not editor_value.get("layers"):
        return None
    alpha = None
    for layer in editor_value["layers"]:
        if layer is None:
            continue
        layer = np.asarray(layer)
        a = layer[..., 3] if layer.ndim == 3 and layer.shape[2] == 4 else (layer.max(axis=-1) if layer.ndim == 3 else layer)
        a = a.astype(np.float32) / 255.0
        alpha = a if alpha is None else np.maximum(alpha, a)
    if alpha is None or alpha.max() == 0:
        return None
    small = cv2.resize(alpha, (IMG, IMG), interpolation=cv2.INTER_AREA) > 0.15
    return torch.from_numpy(small.astype(np.float32))[None, None]

def photo_to_input(photo):
    # centre-crop to a square and shrink to what the model was trained on
    h, w = photo.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    a = cv2.resize(photo[y0:y0 + s, x0:x0 + s, :3], (IMG, IMG), interpolation=cv2.INTER_AREA)
    return to_float(torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1))[None]

def current_image(index, photo):
    return photo_to_input(photo) if photo is not None else to_float(test_u8[int(index)])[None]

# the evaluation classifier's best guesses with how sure it is (it only knows the 10 trained types)
@torch.no_grad()
def classify(x, k=3):
    clf.eval()
    p = F.softmax(clf(x.to(device)), dim=1)[0].cpu()
    top = p.topk(k)
    return [(classes[int(i)], float(v)) for v, i in zip(top.values, top.indices)]

def preview(index, photo):
    x = current_image(index, photo)
    text = ", ".join(f"{name} ({prob * 100:.0f}%)" for name, prob in classify(x))
    return big(x), f"**Classifier's top 3 guesses:** {text}"

# ---- "watch it work": the RePaint loop again, but it hands back snapshots as it goes ----
# It is a copy of repaint_chunk for one image. It makes the same random draws in the same order,
# so for the same seed the final image is identical to repaint(). Only the snapshots are extra.
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg  # plain Agg canvas, safe to use from the app's worker thread

@torch.no_grad()
def repaint_steps(model, x0, mask, jump, resample, n_updates=20, n_snaps=8):
    model.eval()
    x0, mask = x0.to(device), mask.to(device)
    B = x0.shape[0]
    ts = repaint_schedule(jump, resample)
    pairs = list(zip(ts[:-1], ts[1:]))
    n = len(pairs)
    update_at = {max(int(n * (k + 1) / n_updates) - 1, 0) for k in range(n_updates)}
    snap_at = {max(int(n * (k + 1) / n_snaps) - 1, 0) for k in range(n_snaps)}
    snaps, due = [], False  # a snapshot is taken at the next denoising step after one is due
    x = torch.randn_like(x0)
    for i, (t_last, t_cur) in enumerate(pairs):
        due = due or i in snap_at
        down = t_cur < t_last
        if down:
            x_unknown = p_sample_step(model, x, t_last)
            if t_cur >= 0:
                x_known = q_sample(x0, torch.full((B,), t_cur, device=device, dtype=torch.long))
            else:
                x_known = x0
            x = mask * x_unknown + (1 - mask) * x_known
            if due:
                snaps.append((t_cur, x_unknown[0].cpu(), x_known[0].cpu(), x[0].cpu()))
                due = False
        else:
            x = alphas[t_cur].sqrt() * x + betas[t_cur].sqrt() * torch.randn_like(x)
        if i in update_at:
            yield {"i": i + 1, "n": n, "t": t_cur, "down": down, "ts": ts, "snaps": snaps}
    yield {"final": x.cpu(), "n": n, "ts": ts, "snaps": snaps}

# noise level against step: a straight line down without resampling, teeth with it
# each tooth is only j levels tall, so the right panel zooms in on the steps around the dot
def draw_zigzag(ts, step, window=120):
    fig = Figure(figsize=(8, 2.3), dpi=110)
    FigureCanvasAgg(fig)
    full, zoom = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1]})
    full.plot(range(len(ts)), ts, color="#6b7fd7", linewidth=1)
    full.plot([step], [ts[step]], "o", color="#ff9500")
    full.set_xlabel("step of the run")
    full.set_ylabel("noise level t")
    full.set_ylim(-30, T + 30)
    lo = max(0, min(step - window // 2, len(ts) - 1 - window))
    hi = min(len(ts) - 1, lo + window)
    zoom.plot(range(lo, hi + 1), ts[lo:hi + 1], color="#6b7fd7", linewidth=1)
    zoom.plot([step], [ts[step]], "o", color="#ff9500")
    zoom.set_xlabel(f"zoom: steps {lo} to {hi}")
    fig.tight_layout()
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

# one column per snapshot, three rows: model's guess, real photo noised to the same level, combined
# the yellow outline marks the sticker: inside it the real pixels are thrown away, outside it they are kept
def draw_strip(snaps, mask=None, cell=96, gap=4, head=16):
    if not snaps:
        return None
    outline = None
    if mask is not None:
        hole = cv2.resize(mask[0, 0].cpu().numpy().astype(np.uint8), (cell, cell), interpolation=cv2.INTER_NEAREST)
        outline, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    canvas = np.full((head + 3 * (cell + gap), len(snaps) * (cell + gap) + gap, 3), 40, np.uint8)
    for c, (t, *imgs) in enumerate(snaps):
        x0 = gap + c * (cell + gap)
        cv2.putText(canvas, "done" if t < 0 else f"t={t}", (x0, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        for r, img in enumerate(imgs):
            a = np.ascontiguousarray((to01(img) * 255).round().byte().permute(1, 2, 0).numpy())
            y0 = head + r * (cell + gap)
            tile = cv2.resize(a, (cell, cell), interpolation=cv2.INTER_NEAREST)
            if outline is not None:
                cv2.drawContours(tile, outline, -1, (0, 0, 0), 3)       # dark edge so the line shows on the static
                cv2.drawContours(tile, outline, -1, (255, 214, 0), 1)
            canvas[y0:y0 + cell, x0:x0 + cell] = tile
    return canvas

def status_text(ev):
    what = "denoising" if ev["down"] else "stepping back up (resampling)"
    return f"**Step {ev['i']} of {ev['n']}:** noise level t = {ev['t']}, {what}"

SKIP = gr.skip() if hasattr(gr, "skip") else gr.update()  # leave a component as it is while we stream

def run(index, mask_source, shape, seed, resample, photo, editor_value, show, progress=gr.Progress(track_tqdm=True)):
    x = current_image(index, photo)
    if mask_source == "Draw my own":
        m = drawn_mask(editor_value)
        if m is None:
            raise gr.Error("Paint over the image in the drawing box first.")
    else:
        set_seed(int(seed))
        m = make_mask_batch(1, shape)
    dmg = apply_mask_batch(x, m)
    resample = int(resample)
    results = {"Telea": classical_inpaint(dmg, m, "telea"), "Navier-Stokes": classical_inpaint(dmg, m, "ns")}
    set_seed(int(seed))
    if show:
        for ev in repaint_steps(ema, x, m, J_BEST, resample):
            if "final" in ev:
                break
            yield SKIP, SKIP, status_text(ev), draw_zigzag(ev["ts"], ev["i"]), draw_strip(ev["snaps"], m)
        rp = ev["final"]
    else:
        rp = repaint(ema, x, m, jump=J_BEST, resample=resample)
    results[f"RePaint (r={resample})"] = rp
    orig_cls, orig_conf = classify(x)[0]
    dmg_cls = classify(dmg)[0][0]
    gallery = [(big(x), f"original: {orig_cls} ({orig_conf * 100:.0f}%)"), (big(dmg), f"with sticker: {dmg_cls}")]
    rows = []
    for name, out in results.items():
        cls_name = classes[int(predict(clf, out)[0])]
        changed = cls_name != orig_cls  # compared with what the classifier says about the clean image
        gallery.append((big(out), f"{name}: {cls_name}" + (" (class changed)" if changed else "")))
        rows.append({"method": name, "PSNR in hole": round(masked_psnr(out, x, m).item(), 2),
                     "LPIPS in hole": round(masked_lpips(out, x, m).item(), 3),
                     "predicted class": cls_name, "class changed": "yes" if changed else "no"})
    if show:
        yield gallery, pd.DataFrame(rows), "**Done.**", draw_zigzag(ev["ts"], ev["n"]), draw_strip(ev["snaps"], m)
    else:
        yield gallery, pd.DataFrame(rows), "", None, None

with gr.Blocks(title="RePaint on product photos") as demo:
    gr.Markdown("# Removing stickers from product photos with RePaint\nThe filled region is a plausible guess, not a faithful restoration.\n\n"
                f"The classifier only knows these {len(classes)} types: {', '.join(classes)}. Any other item is forced into the nearest one.")
    with gr.Row():
        with gr.Column():
            index = gr.Slider(0, len(test_u8) - 1, value=0, step=1, label="test image")
            photo = gr.Image(label="or upload your own photo (optional, any size)", type="numpy", height=150)
            label = gr.Markdown()
            mask_source = gr.Radio(["Generated sticker", "Draw my own"], value="Generated sticker", label="mask")
            shape = gr.Dropdown(list(MASK_FUNCS), value="rectangle", label="sticker shape")
            seed = gr.Slider(0, 999, value=7, step=1, label="seed")
            resample = gr.Slider(1, 3, value=1, step=1, label="resamplings r")
            show = gr.Checkbox(value=False, label="show the process while it runs (a bit slower)")
            run_btn = gr.Button("Remove the sticker", variant="primary")
        with gr.Column():
            editor = gr.ImageEditor(label="draw over the area to remove", type="numpy", height=340, sources=(),
                                    brush=gr.Brush(default_size=20, colors=["#ff3b30"]))
    with gr.Accordion("Watch it work (tick the box on the left before pressing the button)", open=True):
        status = gr.Markdown()
        zigzag = gr.Image(label="noise level during the run. Left: the whole run. Right: zoom on the orange dot, where each tooth is one resampling", interactive=False, height=230)
        strip = gr.Image(label="snapshots from the run, noisiest on the left", interactive=False)
        gr.Markdown("Rows, top to bottom: **the model's guess** for the whole image at that noise level; "
                    "**your real photo** noised to the same level, which is pasted over everything outside the sticker; "
                    "**the combined image**, which the next step starts from. The yellow outline marks the sticker: "
                    "only the real pixels outside it are used, and the middle row shows what is under it just for reference. "
                    "t = 999 is pure static, t = 0 is clean.")
    gallery = gr.Gallery(columns=5, height="auto", object_fit="contain")
    table = gr.Dataframe(interactive=False)
    index.change(preview, inputs=[index, photo], outputs=[editor, label])
    photo.change(preview, inputs=[index, photo], outputs=[editor, label])
    demo.load(preview, inputs=[index, photo], outputs=[editor, label])
    run_btn.click(run, inputs=[index, mask_source, shape, seed, resample, photo, editor, show],
                  outputs=[gallery, table, status, zigzag, strip])



gr.close_all()
demo.queue().launch(show_error=True, inbrowser=True, share=args.share)

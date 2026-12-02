# Code walkthrough: code with its explanation

This is the colour notebook (`notebooks/RePaint_Colour_Fashion_Products.ipynb`, Study B) in the order it runs. Every code block is copied straight from the notebook or from `demo/demo_local.py`, so it matches the files exactly. Plotting code is left out, and a few print lines remain. Under each block is what it does, line by line where that helps.

Study A (Fashion-MNIST) is the same pipeline with a smaller U-Net and 28x28 grayscale images. The differences are listed at the end.

Conventions used everywhere: images are float tensors in the range -1 to 1, shaped (N, 3, 64, 64). A mask is 1 where a pixel is hidden and 0 where it is visible. `t` is the noise level, 0 (clean) to 999 (pure static).

## 0. Settings (cell 7)

```python
IMG = 64          # image size
N_CLASSES = 10    # keep the 10 most common product types
EPOCHS = 40       # DDPM epochs (resumes from the checkpoint, so you can raise it later)
BATCH = 64
N_FINAL = 300     # images in the final comparison
N_PILOT = 100     # images for the resampling and mask-size experiments
R_BEST, J_BEST = 3, 5   # setting chosen in the main Fashion-MNIST notebook
T = 1000
```

- `IMG` is the image side, `N_CLASSES` the number of article types kept, `EPOCHS` and `BATCH` the training settings.
- `N_FINAL = 300` is the size of the final comparison and `N_PILOT = 100` the size of the pilot experiments.
- `R_BEST, J_BEST = 3, 5` are the RePaint settings used for the final run: three resamplings, jump length five. `T = 1000` is the number of noise steps.

## 1. Data (cells 9 and 10)

```python
CACHE = f"{PROJECT_DIR}/data/products_{IMG}.pt"

# paste onto a white square so nothing gets stretched, then resize
def to_square(img, size=IMG):
    img = img.convert("RGB")
    w, h = img.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), (255, 255, 255))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)

if os.path.exists(CACHE):
    data = torch.load(CACHE)
    print("loaded cached dataset from Drive")
else:
    from datasets import load_dataset
    ds = load_dataset("ashraq/fashion-product-images-small", split="train")
    art = ds["articleType"]
    feat = ds.features["articleType"]
    if hasattr(feat, "names"):  # in case it's stored as a class label
        art = [feat.names[a] for a in art]
    classes = pd.Series(art).value_counts().index[:N_CLASSES].tolist()
    keep = [i for i, a in enumerate(art) if a in classes]
    imgs = np.zeros((len(keep), IMG, IMG, 3), dtype=np.uint8)
    labels = np.zeros(len(keep), dtype=np.int64)
    for k, row in enumerate(tqdm(ds.select(keep), desc="resizing")):
        imgs[k] = np.asarray(to_square(row["image"]))
        labels[k] = classes.index(art[keep[k]])
    data = {"images": torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous(),  # uint8 (N, 3, 64, 64)
            "labels": torch.from_numpy(labels), "classes": classes}
    torch.save(data, CACHE)
```

- `to_square` pastes the photo in the middle of a white square, so nothing is stretched, then shrinks it to 64x64 with bicubic resampling. (The demo's own-photo upload crops to a square instead, so a wide photo loses its sides there but would have been padded here.)
- If the cache file exists it is loaded. This is `products_64.pt`, the file you downloaded for the demo.
- Otherwise the Hugging Face dataset is read and the article types are counted. `value_counts().index[:N_CLASSES]` keeps the 10 most common, so class 0 is the most common type (T-shirts).
- `imgs` holds every kept photo as `uint8`, and `labels` the class number. The final dictionary has the images reordered to (N, 3, 64, 64), the labels, and the class names.

```python
# fixed 90/10 train/test split
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(data["labels"]), generator=g)
n_test = len(perm) // 10
test_idx, train_idx = perm[:n_test], perm[n_test:]

train_u8, train_y = data["images"][train_idx], data["labels"][train_idx]
test_u8, test_y = data["images"][test_idx], data["labels"][test_idx]
print("train:", tuple(train_u8.shape), " test:", tuple(test_u8.shape))

# uint8 -> [-1, 1] floats (we keep the uint8 copy to save RAM)
def to_float(u8):
    return u8.float() / 127.5 - 1

def batches(u8, y, bs, shuffle=True):
    idx = torch.randperm(len(u8)) if shuffle else torch.arange(len(u8))
    for i in range(0, len(idx) - bs + 1 if shuffle else len(idx), bs):
        j = idx[i:i + bs]
        yield to_float(u8[j]), y[j]
```

- A generator with a fixed seed (0) shuffles the indices. The first tenth is the test set (2,544 images) and the rest is training (22,897). The fixed seed is why the demo can rebuild exactly the same split.
- `to_float` turns pixel values 0 to 255 into -1 to 1. The `uint8` copy is kept in memory to save RAM, and conversion happens per batch.
- `batches` is a small data loader. When shuffling it visits the indices in random order and drops the last incomplete batch (`len(idx) - bs + 1`).

## 2. Masks (cell 12)

```python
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

# two watermark-style strokes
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

# 1 = hidden, 0 = visible. one mask per image, shared across the 3 colour channels
def make_mask_batch(n, shape="rectangle"):
    return torch.from_numpy(np.stack([MASK_FUNCS[shape]() for _ in range(n)])).unsqueeze(1)

def apply_mask_batch(images, masks, fill=-1.0):
    return images * (1 - masks) + fill * masks
```

- Each generator returns a 64x64 map of 0s and 1s with a random position and size.
- **Rectangle:** the corner is placed between 6 and 28, the width and height are 14 to 28, and it is cut off at the image edge.
- **Irregular:** one big filled circle (`thickness -1` means filled) with its centre between 18 and 46 and radius 9 to 18, plus three small circles anywhere, radius 4 to 11.
- **Thin:** two straight lines, one 2 to 4 pixels thick and one 2 pixels thick, from the left part of the image to the right part. They look like watermark strokes.
- **Square:** a fixed-size square, used for the hole-size experiment.
- `make_mask_batch` stacks one mask per image into shape (n, 1, 64, 64). The single channel is shared by all three colour channels.
- `apply_mask_batch` is `images * (1 - masks) + (-1) * masks`: keep visible pixels, paint hidden ones black (-1).

## 3. The U-Net (cell 14)

```python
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


model = UNet().to(device)
x = torch.randn(2, 3, IMG, IMG, device=device)
out = model(x, torch.randint(0, T, (2,), device=device))
print("output:", tuple(out.shape))
print("parameters: %.2f million" % (sum(p.numel() for p in model.parameters()) / 1e6))
```

- **`SinusoidalTimeEmbedding`** turns the number `t` into a vector of sines and cosines at different frequencies, so the network can tell noise levels apart.
- **`ResBlock`** normalises (`GroupNorm`), applies SiLU and a 3x3 convolution. It then adds the time information: `time_proj` is a linear layer that turns the time vector into one number per channel, added to every pixel of that channel. After a second normalise, SiLU and convolution it returns `h + self.skip(x)`, which is the residual connection. `skip` is a 1x1 convolution only when the channel count changes.
- **`SelfAttention`** flattens the feature map into a list of positions, lets every position attend to every other (`MultiheadAttention`, 4 heads), and adds the result back to the input.
- **`UNet.__init__`:** `mults=(1, 2, 2, 4)` with `base=64` gives channel counts 64, 128, 128, 256. Level `i` works at 64 divided by 2 to the power `i`, so 64, 32, 16 and 8 pixels. Attention is used only at levels 2 and 3 (16 and 8 pixels), where it is cheap. Each down level is a ResBlock, optional attention, and a stride-2 convolution to halve the size (the last level does not shrink). The middle is ResBlock, attention, ResBlock at 8x8. The up path mirrors the down path, and each up ResBlock takes `ch + c` input channels because the skip features are concatenated.
- **`UNet.forward`:** the time embedding is computed once. On the way down, each level's output is saved in `skips` before shrinking. On the way up, `torch.cat([h, skips.pop()], dim=1)` joins the matching saved features, so fine detail survives the bottleneck. The last convolution outputs 3 channels: the **predicted noise**, same shape as the input.
- The last four lines are a quick shape check: a random input goes in, the output must have the same shape, and the parameter count is printed (8.83 million).

## 4. DDPM maths (cell 16)

```python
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
```

- `betas` is the noise added at each step, growing linearly from 0.0001 to 0.02. `alphas = 1 - betas`. `alpha_bar` is the running product of `alphas`: how much of the original image is left at step `t`.
- `post_var`, `post_coef_x0` and `post_coef_xt` are the coefficients of the reverse step, computed once.
- `extract(a, t)` picks the value of `a` at each image's step and reshapes it so it multiplies a whole image.
- **`q_sample(x0, t)`** jumps straight to noise level `t`: `sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * noise`. It is used for training and, in RePaint, to noise the real photo.
- **`ddpm_loss`** picks a random `t` for each image, noises it, asks the model to predict the noise, and returns the mean squared error. Mixed precision (`autocast`) is used only on a CUDA GPU, and `.float()` keeps the loss itself in full precision.
- **`p_sample_step`** is one denoising step from `t` to `t - 1`:
  1. The model predicts the noise `eps`.
  2. `x0_hat` is the model's estimate of the clean image, forced into [-1, 1] with `.clamp`.
  3. `mean = post_coef_x0 * x0_hat + post_coef_xt * x_t` mixes that estimate with the current noisy image.
  4. Unless `t` is 0, random noise scaled by `sqrt(post_var[t])` is added.
- **`sample`** starts from random static and calls `p_sample_step` from 999 down to 0. This is plain generation, without RePaint.

## 5. Training (cell 18)

```python
CKPT = f"{PROJECT_DIR}/checkpoints/ddpm_color.pt"
LR = 2e-4
EMA_DECAY = 0.999

set_seed(42)
ddpm = UNet().to(device)
ema = copy.deepcopy(ddpm).eval()
for p in ema.parameters():
    p.requires_grad_(False)
opt = torch.optim.Adam(ddpm.parameters(), lr=LR)
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

start_epoch, epoch_losses = 0, []
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=device, weights_only=False)
    ddpm.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
    start_epoch, epoch_losses = ck["epoch"], ck["losses"]
    print(f"Resumed from checkpoint: {start_epoch} epochs already done")
else:
    print("No checkpoint found, starting from scratch")

@torch.no_grad()
def ema_update(ema_model, model, decay):
    for pe, pm in zip(ema_model.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)

steps_per_epoch = len(train_u8) // BATCH
for epoch in range(start_epoch, EPOCHS):
    ddpm.train()
    t0 = time.time()
    running = []
    for x, _ in tqdm(batches(train_u8, train_y, BATCH), total=steps_per_epoch, desc=f"epoch {epoch+1}/{EPOCHS}", leave=False):
        x = x.to(device, non_blocking=True)
        x = torch.where(torch.rand(len(x), 1, 1, 1, device=device) < 0.5, x.flip(3), x)  # random horizontal flip
        loss = ddpm_loss(ddpm, x)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ddpm.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema_update(ema, ddpm, EMA_DECAY)
        running.append(loss.item())

    epoch_losses.append(float(np.mean(running)))
    secs = time.time() - t0
    left = (EPOCHS - epoch - 1) * secs / 60
    print(f"epoch {epoch+1:3d}/{EPOCHS}  loss {epoch_losses[-1]:.4f}  time {secs:.0f}s  (about {left:.0f} min left)")
    torch.save({"model": ddpm.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                "epoch": epoch + 1, "losses": epoch_losses}, CKPT)

    if (epoch + 1) % 10 == 0:
        show_grid(sample(ema, n=16, show_progress=False), f"EMA samples after epoch {epoch+1}")
```

- `ddpm` is the model being trained. `ema` is a copy with gradients turned off, which is only updated by averaging. If a checkpoint file exists, everything (model, EMA, optimiser, epoch count, loss history) is loaded, so training resumes.
- `ema_update` does `ema = decay * ema + (1 - decay) * model` for every weight with `decay = 0.999`. The EMA weights give smoother, better samples and are what every later step uses.
- For each batch: images are randomly flipped left to right half the time (`x.flip(3)`, a data augmentation that is not mentioned in the report); `ddpm_loss` is computed; `scaler.scale(loss).backward()` backpropagates with mixed precision; `scaler.unscale_` plus `clip_grad_norm_(..., 1.0)` caps the update size; `scaler.step` and `scaler.update` apply it; then `ema_update`.
- After every epoch the checkpoint is saved. That file is `ddpm_color.pt`, and the EMA weights are stored under the key `"ema"`. Every 10 epochs a grid of generated samples is shown as a quality check.

## 6. RePaint (cell 21)

```python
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
```

This is the core of the project.

- **`repaint_schedule(jump, resample)`** returns the list of noise levels to visit, such as 999, 998, ..., 0, then -1 for the clean image. Going down one step is a denoise. Every `jump` steps going down, the loop climbs back up `jump` steps (`t += 1`) and goes down again, `resample - 1` extra times (tracked in the `jumps` dictionary). With `resample = 1` it never climbs. With `r = 3, j = 5` the list has about 5,000 entries, but only the down steps call the network.
- **`repaint_chunk`** works on one batch.
  - `pairs` are consecutive entries `(t_last, t_cur)` of the schedule, meaning where we are and where we go next.
  - `x` starts as pure random noise.
  - If `t_cur < t_last`, this is a **down step**. `p_sample_step` gives `x_unknown`, the model's one-step denoised guess for the whole image. `x_known` is the real image noised to level `t_cur` using `q_sample`, or the clean image `x0` at the very end (`t_cur = -1`). Then the **key line**: `x = mask * x_unknown + (1 - mask) * x_known` keeps the model's guess inside the hole and the real pixels everywhere else.
  - Otherwise this is an **up step**: `x = sqrt(alpha_t) * x + sqrt(beta_t) * noise` is one forward noising step on the whole image. This is the resampling.
- **`repaint`** splits large batches into chunks of 150 so they fit in memory, runs each chunk, and joins the results on the CPU.
- Because of the final step, the visible pixels come back exactly as they were (the check in the notebook printed a maximum difference of 0.0).

## 7. Classical baselines (cell 24)

```python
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
```

- OpenCV wants 8-bit images shaped (height, width, 3), so `to_uint8` and `from_uint8` convert between that and our [-1, 1] tensors.
- `classical_inpaint` converts the batch, turns the mask into a 0/1 `uint8` array, and calls `cv2.inpaint` on each image with the Telea or Navier-Stokes flag and radius 3. The result is pasted back only into the hole (`m * out + (1 - m) * im`), so the visible pixels are guaranteed identical, as with RePaint.
- `mean_fill` sums the visible pixels per channel, divides by how many there are, and puts that average colour into the hole.

## 8. The classifier judge (cell 25)

```python
# small CNN judge, trained on clean images only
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

CLF_CKPT = f"{PROJECT_DIR}/checkpoints/classifier_color.pt"
set_seed(42)
clf = SmallCNN().to(device)
if os.path.exists(CLF_CKPT):
    clf.load_state_dict(torch.load(CLF_CKPT, map_location=device))
    print("Loaded saved classifier")
else:
    opt_c = torch.optim.Adam(clf.parameters(), lr=1e-3)
    for epoch in range(8):
        clf.train()
        for xb, yb in batches(train_u8, train_y, 128):
            xb, yb = xb.to(device), yb.to(device)
            xb = torch.where(torch.rand(len(xb), 1, 1, 1, device=device) < 0.5, xb.flip(3), xb)
            loss = F.cross_entropy(clf(xb), yb)
            opt_c.zero_grad(); loss.backward(); opt_c.step()
        print(f"epoch {epoch+1}  test acc {test_accuracy(clf)*100:.2f}%")
    torch.save(clf.state_dict(), CLF_CKPT)
print("clean test accuracy: %.2f%%" % (test_accuracy(clf) * 100))
```

- `SmallCNN` has three blocks. Each block is two 3x3 convolutions with batch norm and ReLU, then max-pooling that halves the size (64 to 32 to 16 to 8). After flatten (128 channels x 8 x 8) come dropout, a 128-unit layer, dropout again and 10 outputs.
- `predict` runs it in batches of 500 and returns the winning class number for each image.
- If a saved classifier exists it is loaded. Otherwise it is trained for 8 epochs with Adam (learning rate 1e-3), cross-entropy loss and the same random left-right flip. The notebook printed 91.71% test accuracy, the number the Mac check reproduced.
- It is trained on clean images only. It is a judge, not part of the inpainting.

## 9. Metrics (cell 27)

```python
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

# scores one method on an eval set, returns one row for the results table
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
```

- `to01` maps [-1, 1] to [0, 1], the range the image metrics expect.
- **`masked_psnr`** squares the error only where `mask = 1`, divides by the number of hidden values (3 times the hidden pixels, for the three channels), and returns `10 * log10(1 / mse)`. `mse.clamp(min=1e-10)` makes a perfect fill read 100 dB instead of infinity.
- **`masked_ssim`** computes SSIM for the whole image with `full=True`, which returns a per-pixel map, then averages that map only over hole pixels.
- **`masked_lpips`** runs the AlexNet-based LPIPS with `spatial=True`, which returns a per-pixel distance map, then averages inside the hole. It works in chunks of 100 images.
- `timed` runs a function and returns its result and the time taken. On a CUDA GPU it synchronises first, because GPU work is asynchronous and the clock would otherwise be wrong.
- **`evaluate_method`** builds one row of the results table for one method. `preds` are the classifier's guesses on the inpainted images. `acc_recovery = (acc - acc_m) / (acc_clean - acc_m)`, guarded against dividing by nearly zero. `changed` counts images where the prediction differs from the clean prediction, restricted to images that were correct when clean (`& correct_clean`). `class_change_rate` divides by how many were correct when clean.

## 10. Final comparison (cell 29)

```python
g = torch.Generator().manual_seed(123)
idx_f = torch.randperm(len(test_u8), generator=g)[:N_FINAL]
fx, fy = to_float(test_u8[idx_f]), test_y[idx_f]
f_clean = predict(clf, fx)
print(f"final set: {N_FINAL} images, clean accuracy {(f_clean == fy).float().mean().item()*100:.1f}%")

f_masks, f_acc_m = {}, {}
for k, shape in enumerate(MASK_FUNCS):
    set_seed(3000 + k)
    f_masks[shape] = make_mask_batch(N_FINAL, shape)
    f_acc_m[shape] = (predict(clf, apply_mask_batch(fx, f_masks[shape])) == fy).float().mean().item()
    print(f"  {shape:9s} coverage {f_masks[shape].mean().item()*100:5.1f}%  accuracy with hole black {f_acc_m[shape]*100:.1f}%")

FINAL_CSV = f"{PROJECT_DIR}/results/final_shapes_color.csv"
PI_PATH = f"{PROJECT_DIR}/results/final_per_image_color.pt"
OUT_PATH = f"{PROJECT_DIR}/results/final_outputs_color.pt"
rows = pd.read_csv(FINAL_CSV).to_dict("records") if os.path.exists(FINAL_CSV) else []
per_img = torch.load(PI_PATH) if os.path.exists(PI_PATH) else {}
outputs = torch.load(OUT_PATH) if os.path.exists(OUT_PATH) else {}
done = {(r["method"], r["mask_shape"]) for r in rows}

for shape in MASK_FUNCS:
    m = f_masks[shape]
    dmg = apply_mask_batch(fx, m)
    methods = [("mean-fill", lambda: mean_fill(dmg, m)),
               ("telea", lambda: classical_inpaint(dmg, m, "telea")),
               ("navier-stokes", lambda: classical_inpaint(dmg, m, "ns")),
               (f"RePaint r={R_BEST},j={J_BEST}", lambda: repaint(ema, fx, m, jump=J_BEST, resample=R_BEST))]
    for name, fn in methods:
        if (name, shape) in done:
            continue
        set_seed(7)
        out, sec = timed(fn)
        row, preds = evaluate_method(name, out, fx, fy, m, f_clean, f_acc_m[shape], sec, mask_shape=shape)
        rows.append(row)
        per_img[f"{name}|{shape}"] = {"psnr": masked_psnr(out, fx, m), "ssim": masked_ssim(out, fx, m),
                                      "lpips": masked_lpips(out, fx, m), "pred": preds}
        outputs[f"{name}|{shape}"] = out[:24]  # keep a few outputs for the figures
        pd.DataFrame(rows).to_csv(FINAL_CSV, index=False)
        torch.save(per_img, PI_PATH)
        torch.save(outputs, OUT_PATH)
        print(f"  {shape}: {name} done ({sec:.1f}s)")

fin = pd.DataFrame(rows)
print(fin.sort_values(["mask_shape", "method"])[["mask_shape", "method", "seconds_total", "psnr_hidden", "ssim_hidden",
      "lpips_hidden", "acc_masked", "acc_inpainted", "acc_recovery", "n_class_changed", "class_change_rate"]]
      .round(3).to_string(index=False))
```

- A generator with a fixed seed (123) picks the 300 final test images. `f_clean` is the classifier's prediction on the clean images.
- Each mask shape gets its own fixed seed (`3000 + k`), so every method sees exactly the same images and holes. `f_acc_m` is the accuracy with the hole left black, the baseline for accuracy recovery.
- The four methods are put in a list as small functions. For each one, `set_seed(7)` runs first so RePaint always starts from the same noise. The method is run and timed, scored with `evaluate_method`, and the per-image PSNR, SSIM, LPIPS and predictions are stored for the bootstrap. Only 24 outputs per method are kept for the figures.
- The CSV and the stored tensors are saved after every method, and finished (method, shape) pairs are skipped on a rerun. That is what let the long Colab run survive disconnects.

## 11. Paired bootstrap (cell 30)

```python
# paired bootstrap: RePaint minus Navier-Stokes on the same images, 95% intervals
rng = np.random.default_rng(0)
y, pc = fy.numpy(), f_clean.numpy()
correct_clean = (pc == y).astype(np.float64)
boot_idx = rng.integers(0, len(y), size=(2000, len(y)))
RP = f"RePaint r={R_BEST},j={J_BEST}"

def boot_stats(shape, key):
    d = per_img[key]
    pred = d["pred"].numpy()
    acc_inp = (pred == y).astype(np.float64)
    changed = ((pred != pc) & (pc == y)).astype(np.float64)
    return {"PSNR (higher better)": d["psnr"].numpy()[boot_idx].mean(1),
            "SSIM (higher better)": d["ssim"].numpy()[boot_idx].mean(1),
            "LPIPS (lower better)": d["lpips"].numpy()[boot_idx].mean(1),
            "accuracy (higher better)": acc_inp[boot_idx].mean(1),
            "class-change rate (lower better)": changed[boot_idx].sum(1) / np.maximum(correct_clean[boot_idx].sum(1), 1)}

table = []
for shape in MASK_FUNCS:
    a, b = boot_stats(shape, f"{RP}|{shape}"), boot_stats(shape, f"navier-stokes|{shape}")
    for metric in a:
        diff = a[metric] - b[metric]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        hb = "higher" in metric
        verdict = "RePaint better" if ((lo > 0) if hb else (hi < 0)) else (
                  "RePaint worse" if ((hi < 0) if hb else (lo > 0)) else "no clear difference")
        table.append({"shape": shape, "metric": metric, "RePaint - NS": np.nanmean(diff),
                      "CI low": lo, "CI high": hi, "verdict": verdict})
boot_df = pd.DataFrame(table)
boot_df.to_csv(f"{PROJECT_DIR}/results/bootstrap_color.csv", index=False)
print(boot_df.round(4).to_string(index=False))
```

- `boot_idx` is a table of 2,000 rows, each holding 300 random image indices drawn with replacement. The same table is used for both methods, which is what makes the comparison **paired**.
- `boot_stats` recomputes five numbers for each of the 2,000 resamples: mean PSNR, SSIM and LPIPS, accuracy, and the class-change rate (changed images divided by the number correct when clean in that resample).
- For each metric it subtracts Navier-Stokes from RePaint within each resample, giving 2,000 differences. `np.nanpercentile(diff, [2.5, 97.5])` is the 95% interval.
- The verdict rule: for "higher is better" metrics the result counts as clear only if the whole interval is above zero, and for "lower is better" only if it is below zero. If the interval straddles zero it says "no clear difference", and if it lies entirely on the bad side it says "RePaint worse". The table is saved as `bootstrap_color.csv`, which is Table 4 of the report.

## 12. Demo code (`demo/demo_local.py`, the same as notebook cell 38)

These pieces were added after the report was submitted.

```python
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
```

- `classify` runs the classifier on one image and returns the top `k` classes with their probabilities (`softmax` turns the raw scores into percentages, `topk` keeps the best three).
- `preview` builds the label shown under the selected image: the three guesses with their percentages.

```python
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
```

- **`repaint_steps`** is a copy of `repaint_chunk` for one image that also yields snapshots. It makes exactly the same random draws in the same order, so for the same seed its final image is identical to `repaint()` (I checked this: the largest difference was 0.0, including with resampling).
- `update_at` and `snap_at` choose which steps produce a progress update (20 of them) and which produce a snapshot (8). A snapshot is taken at the next down step, and stores the model's guess, the noised real image, and the combined image.
- **`draw_zigzag`** plots the noise level against the step. The left panel is the whole run and the right panel zooms in around the orange dot, where each tooth is one resampling. It uses matplotlib's plain `Figure` and `FigureCanvasAgg` instead of `pyplot`, which is safe to call from a background thread.
- **`draw_strip`** builds the picture of snapshots with plain NumPy and OpenCV. Each column is a snapshot and the three rows are the model's guess, the noised real photo and the combined image. If a mask is given, `cv2.findContours` finds the sticker's outline and `cv2.drawContours` draws it on every tile, in dark first and then yellow.
- `status_text` writes the "Step i of n" line, and `SKIP` tells Gradio to leave a component unchanged while results stream in.

```python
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
```

- `run` is the function behind the button, and it is a generator (it uses `yield`), so Gradio can show updates as it goes.
- It picks the image (a test image or an uploaded photo), builds the mask (generated with the seed, or drawn by you), and blacks out the hole.
- The two classical baselines are computed first. Then `set_seed` runs, and RePaint is run either with streaming (`repaint_steps`, if the box is ticked) or normally (`repaint`).
- It then classifies the original, the damaged image, and each output. A method's output is marked "class changed" if its class differs from the original's prediction. Note that the demo compares against the original's prediction even if that prediction was wrong, whereas the report only counts images the classifier got right when clean.
- It returns the gallery, the metrics table, the status text and the two process pictures.

## Where Study A (Fashion-MNIST) differs

- **Images:** 28x28 with 1 channel, so the masks are generated at that scale (the mask functions take `height=28, width=28`). Hidden pixels are set to black as in Study B.
- **U-Net (2.03M parameters):** two shrinking steps (28 to 14 to 7). There is a ResBlock at 28x28 and one at 14x14 (the 14x14 one has 128 channels), then at 7x7 a ResBlock, self-attention and a ResBlock. On the way up it upsamples with `F.interpolate` (nearest), concatenates the saved features from the same level, and applies a ResBlock. It is written out level by level instead of with a loop, which makes it easier to read.
- **LPIPS** needs 3 channels and works better above 28x28, so `masked_lpips` upsamples the images and masks to 64x64 and repeats the grayscale channel three times.
- **PSNR** divides by the hidden pixels only, because there is one channel.
- **Extra experiments:** the jump-length sweep, three-seed repeats and the full pilot set live in Study A's notebook (sections 11A and 11B).
- **`repaint`** is a single function with no chunking, since the images are small.

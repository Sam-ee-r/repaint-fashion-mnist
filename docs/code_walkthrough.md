# Code walkthrough

The real code from the project, with an explanation next to each piece. Every code block is copied from the notebook cell named above it, so it is exactly what ran. The main source is the colour notebook (`notebooks/RePaint_Colour_Fashion_Products.ipynb`), which is also what `demo/demo_local.py` is built from. Study A's notebook has the same pipeline with a smaller U-Net, and its differences are at the end.

Words you may need: `x0` is the real clean image, `t` is the noise level (0 is clean, 999 is pure static), `T = 1000`, `mask` is 1 on hidden pixels and 0 on visible ones.

| Part | What it does |
|---|---|
| 1 | Settings, data, split |
| 2 | Masks |
| 3 | The U-Net |
| 4 | DDPM maths: noising, loss, one denoising step |
| 5 | Training |
| 6 | RePaint |
| 7 | Classical baselines |
| 8 | Classifier |
| 9 | Metrics |
| 10 | Final comparison |
| 11 | Paired bootstrap |
| 12 | The demo functions |
| 13 | What differs in Study A |

---

## 1. Settings, data and the split

**Say it simply:** one dataset of 64x64 product photos, 10 article types, split once with a fixed seed so train and test never change.

Settings (colour notebook, cell 7):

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

- `EPOCHS`, `BATCH`: training length and batch size. `N_FINAL` (300) and `N_PILOT` (100) are how many test images the final and pilot experiments use.
- `R_BEST, J_BEST = 3, 5`: the RePaint setting used for the final comparison (3 resamplings, jump length 5).

Loading the photos (cell 9):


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

- `to_square` pastes each photo onto a white square canvas first, so a wide or tall photo is not stretched, then shrinks it to 64x64.
- The `else` branch runs once: it downloads the dataset, counts article types, keeps the 10 most common (`classes`), and fills a `uint8` array. The result is saved to `CACHE`, so later runs just load it. `products_64.pt` is that file.
- Stored shape is `(N, 3, 64, 64)`, with pixel values 0 to 255.

The split and helpers (cell 10):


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

- A random generator with a fixed seed (`manual_seed(0)`) shuffles the indices, so the split is identical every time. The first 10% is test, the rest is train. The demo repeats these exact lines, so it uses the same test images.
- `to_float` maps 0 to 255 into the range -1 to 1. Everything from here on, including the model, works in that range.
- `batches` yields shuffled batches. When shuffling, it drops a last partial batch, so every batch has the same size.

---

## 2. Masks

**Say it simply:** a mask is a 64x64 grid of 0s and 1s. A 1 means that pixel is hidden.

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

- **Rectangle:** a random top-left corner and a random width and height (14 to 28 pixels), clipped at the image edge.
- **Irregular:** one big circle near the middle plus three small circles anywhere. `cv2.circle(..., -1)` means a filled circle.
- **Thin:** two lines drawn with `cv2.line`, like watermark strokes.
- `make_mask_batch` stacks one mask per image and adds a channel dimension, giving shape `(N, 1, 64, 64)`. The single channel is shared by all three colour channels.
- `apply_mask_batch` is `images * (1 - masks) + fill * masks`. Visible pixels are kept, and hidden pixels become -1, which is black.

---

## 3. The U-Net

**Say it simply:** a network that takes a noisy image and the noise level, and outputs its guess of the noise. It squeezes the image down, thinks, then expands it back, with shortcuts so fine detail survives.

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

- **`SinusoidalTimeEmbedding`:** turns the number `t` into a vector of sines and cosines at different frequencies. That is how the network knows the noise level.
- **`ResBlock`:** normalise, SiLU, convolve. Then `time_proj` turns the time vector into one number per channel, and it is added to the feature map. Then a second convolution. The last line adds the input back (`h + self.skip(x)`), which is the residual connection.
- **`SelfAttention`:** flattens the image into a list of positions, lets every position look at all the others, then adds the result back.
- **`UNet.__init__`:** `mults=(1, 2, 2, 4)` means channel counts 64, 128, 128, 256 at four resolutions (64, 32, 16 and 8 pixels wide). Attention is used only at the two smallest (`attn_levels=(2, 3)`), because attention over many pixels is expensive.
- **Down path:** each level is ResBlock, then attention if the level has it, then a stride-2 convolution that halves the size. `skips.append(h)` saves the features just before each shrink.
- **Middle:** ResBlock, attention, ResBlock at 8x8.
- **Up path:** `torch.cat([h, skips.pop()], dim=1)` glues the saved features from the same level onto the upsampled ones. That is the U-Net shortcut. Then ResBlock, attention, and `Upsample` doubles the size.
- **Output:** GroupNorm, SiLU and a convolution back to 3 channels. The output has the same shape as the input and is read as the predicted noise.
- This model has 8.83M parameters.

---

## 4. DDPM maths

**Say it simply:** add noise to a real image in one jump (`q_sample`), ask the model to guess the noise, and score the guess (`ddpm_loss`). To generate, take one small cleaning step at a time (`p_sample_step`).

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

- **`betas`:** how much noise is added at each step, rising steadily from 0.0001 to 0.02. `alphas = 1 - betas`. `alpha_bar` is the running product, the fraction of the original signal left at step t.
- **`extract(a, t)`:** picks `a[t]` for each image in the batch and reshapes it to `(B, 1, 1, 1)` so it multiplies a whole image.
- **`q_sample`:** `sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * noise`. A noisy version of `x0` at level t, in one step, with no loop.
- **`ddpm_loss`:** pick a random `t` for every image, noise it, run the model, and compare with the true noise using mean squared error. The `autocast` line only matters on an NVIDIA GPU, where it uses 16-bit maths for speed.
- **`p_sample_step`:**
  1. The model predicts the noise `eps`.
  2. `x0_hat` is the model's estimate of the clean image, and `.clamp(-1, 1)` keeps it in range.
  3. `mean` blends `x0_hat` and the current image with the posterior coefficients. It is the average of the previous step.
  4. It adds random noise scaled by `post_var`, except at `t = 0`, where no noise is added.
- **`sample`:** starts from `randn` static and calls `p_sample_step` for t = 999 down to 0. This is plain generation, with no mask.

---

## 5. Training

**Say it simply:** show the model noisy images over and over and nudge its weights to make better noise guesses. Keep a smoothed copy of the weights (EMA) for sampling.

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

- **Resume:** if `ddpm_color.pt` exists it reloads the weights, the EMA weights, the optimiser and the epoch count, so a Colab disconnect loses little.
- **`ema`:** a copy of the model that never trains (`requires_grad_(False)`). `ema_update` does `ema = 0.999 * ema + 0.001 * model` after every batch, a slow-moving average of the weights.
- **`GradScaler`:** guards 16-bit training against tiny gradients disappearing. It is enabled only on CUDA.
- **Per batch:**
  1. Randomly flip each image left to right (a data augmentation, not mentioned in the report).
  2. Compute `ddpm_loss`.
  3. `scale(loss).backward()` computes gradients.
  4. `unscale_` then `clip_grad_norm_(..., 1.0)` caps the gradient size.
  5. `scaler.step(opt)` is the Adam update.
  6. `ema_update`.
- **Every epoch:** record the average loss and save a checkpoint with the keys `model`, `ema`, `opt`, `epoch` and `losses`. The demo loads `ckpt["ema"]`.
- **Every 10 epochs:** draw sample images, as a progress check.

---

## 6. RePaint, the heart of the project

**Say it simply:** run the normal denoising loop, but after every step overwrite the visible pixels with the real image (noised to the matching level). Sometimes climb back up in noise and redo a stretch.

First the schedule, which is the list of noise levels to visit:

```python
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
```

- `jumps` records how many extra visits each jump point still gets (`resample - 1`).
- Each pass of the `while` loop denoises one step down (`t -= 1`, then record `t`). At a jump point with visits left it climbs back up `jump` steps (`t += 1`, record `t`, `jump` times), and the loop then denoises that stretch again.
- The final `-1` stands for the clean image.

A real example from running this exact function, with `T = 10` so it fits on a line:

- `repaint_schedule(1, 1)` gives `[9, 8, 7, 6, 5, 4, 3, 2, 1, 0, -1]`. This is r = 1, so it never climbs. Ten denoising steps, then the final `-1`.
- `repaint_schedule(jump=2, resample=2)` gives `[9, 8, 7, 6, 7, 8, 7, 6, 5, 4, 5, 6, 5, 4, 3, 2, 3, 4, 3, 2, 1, 0, 1, 2, 1, 0, -1]`. Reading it pair by pair, the moves are: down, down, down, UP, UP, down, down, down, down, UP, UP, down, down, down, down, UP, UP, down, down, down, down, UP, UP, down, down, down. The "UP" moves are the resampling, where noise is added back.

Then the sampler itself:

```python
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

- `ts` is the schedule, and `pairs = list(zip(ts[:-1], ts[1:]))` turns it into `(where we are, where we go next)` pairs.
- `x = torch.randn_like(x0)` starts from pure static.
- **Going down** (`t_cur < t_last`):
  1. `x_unknown = p_sample_step(model, x, t_last)` is the model's one-step cleaned guess for the whole image.
  2. `x_known = q_sample(x0, t_cur)` is the real photo with static added to the new, slightly lower level. At the very end (`t_cur = -1`) it is `x0` itself.
  3. **The key line:** `x = mask * x_unknown + (1 - mask) * x_known`. Where `mask` is 1 (the sticker) it keeps the model's guess. Where it is 0 (visible) it keeps the real photo.
- **Going up:** `x = sqrt(alpha) * x + sqrt(beta) * noise` adds one step of noise back to the whole combined image. This is resampling.
- Only the pixels where `mask = 1` are ever taken from the model, and the visible pixels come from `x0`. That is why the visible region comes back with a maximum difference of 0.0.
- `repaint` splits a big batch into chunks of 150 so it fits in memory, and joins the results.
- Cost: only the going-down branch calls the network. The going-up branch is one cheap line.

---

## 7. Classical baselines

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

- OpenCV wants 8-bit images in height, width, channels order, so `to_uint8` and `from_uint8` convert to and from our -1 to 1 tensors.
- `cv2.inpaint` with `INPAINT_TELEA` or `INPAINT_NS` (Navier-Stokes) fills the hole from its edges inwards, within a radius of 3 pixels.
- The last two lines of `classical_inpaint` paste the result only into the hole, so visible pixels stay exact, exactly as RePaint's do.
- `mean_fill` averages the visible pixels per colour channel and puts that colour in the hole.

---

## 8. The classifier (the judge)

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
```

- `block` is two convolutions, each with batch normalisation and ReLU, then a max-pool that halves the size. Three blocks take 64 to 32 to 16 to 8, with 32, 64 and 128 channels. That is why the first dense layer expects `128 * 8 * 8` inputs.
- Dropout (0.3) and a 128-unit layer, then 10 outputs, one per class.
- `predict` runs it in batches of 500 and returns the class with the highest score. `test_accuracy` is accuracy on the held-out test split.
- If a saved classifier exists it is loaded. Otherwise it trains for 8 epochs on clean training images with cross-entropy loss and random flips. It never sees masked or inpainted images, and it is not part of RePaint.

---

## 9. Metrics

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

- **`masked_psnr`:** convert to 0 to 1, then the squared error only where `mask = 1`, divided by the number of hidden values (`3 *` for three colour channels). `10 * log10(1 / mse)` is the PSNR. `mse.clamp(min=1e-10)` is what caps a perfect match at 100 dB.
- **`masked_ssim`:** `full=True` returns a map of local similarity for the whole image. The code averages only the pixels inside the hole.
- **`masked_lpips`:** `spatial=True` makes LPIPS return a map instead of one number. The code averages it inside the hole.
- **`timed`:** a stopwatch that waits for the GPU to finish, so timings are honest.
- **`evaluate_method`:** turns one method's outputs into one row of the results table:
  - `acc` is the classifier's accuracy on the inpainted images.
  - `acc_recovery` is `(acc - acc_m) / (acc_clean - acc_m)`, where `acc_m` is accuracy with the hole left black.
  - `changed` counts images where the prediction differs from the clean image's prediction, only among images that were correct when clean.
  - `class_change_rate` is `changed` divided by the number of images correct when clean.

---

## 10. The final comparison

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
```

- A generator with a fixed seed (123) picks the 300 final test images. Each mask shape gets its own fixed seed (`3000 + k`), so every method sees the same images and the same holes.
- `set_seed(7)` runs right before each method, so RePaint always starts from the same noise.
- Each entry in `methods` is a name and a small function that produces that method's output.
- After every method it saves the CSV and the per-image scores (`per_img`), so a disconnect loses nothing and a rerun skips finished work (`done`). The per-image scores are what the bootstrap uses next.

---

## 11. Paired bootstrap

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
```

- `boot_idx` is a table of 2,000 rows by 300 columns of random image indices, drawn with replacement. One row is one resampled test set.
- The **same table** is used for RePaint and for Navier-Stokes. That is what makes it a paired bootstrap: both methods are scored on the same resampled images.
- `boot_stats` computes each metric's average on every resampled set: PSNR, SSIM, LPIPS, accuracy, and the class-change rate (changes divided by the number of right-when-clean images in that resample).
- `diff = a[metric] - b[metric]` is RePaint minus Navier-Stokes in each of the 2,000 resamples.
- `np.nanpercentile(diff, [2.5, 97.5])` gives the 95% interval.
- The verdict is "RePaint better" only if the whole interval is on the good side of zero, which is above zero for "higher is better" metrics and below zero for "lower is better" ones. If the interval crosses zero it says "no clear difference".

---

## 12. The demo functions

These are in `demo/demo_local.py` and the colour notebook's demo cell. First the classifier's top guesses, then the snapshot version of RePaint and its two drawing helpers:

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
```

- **`classify`:** runs the classifier, applies softmax to turn the scores into percentages, and keeps the top 3.
- **`repaint_steps`:** the same loop as `repaint_chunk`, for one image, but a generator. It makes the same random draws in the same order, so the final image is identical to `repaint`. I checked that (maximum difference 0.0). The extras are the snapshots and updates it yields.
  - `update_at` and `snap_at` choose when to send a progress update (20 times) and when to take a snapshot (8 times).
  - A snapshot stores `(t, model's guess, real photo noised, combined)`.
- **`draw_zigzag`:** plots noise level against step. The right panel zooms in so each tooth of the resampling zigzag is visible.
- **`draw_strip`:** builds the three-row picture with one column per snapshot, and draws a yellow outline around the sticker in every tile.

Then the function the button calls:

```python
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
```

- It is a generator (`yield`), so Gradio updates the page as it goes.
- It builds the mask: either your drawing or a generated one. `apply_mask_batch` makes the damaged image.
- It runs Telea and Navier-Stokes first. Then it sets the seed and runs RePaint, either streaming through `repaint_steps` when the box is ticked, or plain `repaint`.
- Then it classifies the original, the damaged image and each output. It builds the gallery with captions (`class changed` is shown when the class differs from the original's), and a table of PSNR, LPIPS and predicted class per method.

---

## 13. What differs in Study A (Fashion-MNIST)

The pipeline is the same. The differences:
- Images are 28x28 with 1 channel, and the metrics and masks are scaled to match. LPIPS needs 3 channels, so the notebook upsamples to 64 and repeats the channel.
- The U-Net is written out level by level instead of with a loop, and has 2 resolution levels (28 to 14 to 7), with attention only in the middle. It has 2.03M parameters.

```python
class UNet(nn.Module):
    def __init__(self, base=64, time_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(base),
            nn.Linear(base, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim),
        )
        self.in_conv = nn.Conv2d(1, base, 3, padding=1)

        # going down: 28 -> 14 -> 7
        self.down1 = ResBlock(base, base, time_dim)
        self.pool1 = nn.Conv2d(base, base, 3, stride=2, padding=1)
        self.down2 = ResBlock(base, base * 2, time_dim)
        self.pool2 = nn.Conv2d(base * 2, base * 2, 3, stride=2, padding=1)

        self.mid1 = ResBlock(base * 2, base * 2, time_dim)
        self.mid_attn = SelfAttention(base * 2)
        self.mid2 = ResBlock(base * 2, base * 2, time_dim)

        # going up, channels include the skip connections
        self.up2 = ResBlock(base * 4, base * 2, time_dim)
        self.up1 = ResBlock(base * 3, base, time_dim)

        self.out_norm = nn.GroupNorm(8, base)
        self.out_conv = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)
        h = self.in_conv(x)

        h = self.down1(h, t_emb);  s1 = h
        h = self.pool1(h)
        h = self.down2(h, t_emb);  s2 = h
        h = self.pool2(h)

        h = self.mid2(self.mid_attn(self.mid1(h, t_emb)), t_emb)

        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.up2(torch.cat([h, s2], dim=1), t_emb)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.up1(torch.cat([h, s1], dim=1), t_emb)

        return self.out_conv(F.silu(self.out_norm(h)))
```

- `down1`, `down2` and the two strided convolutions shrink 28 to 14 to 7. `s1` and `s2` are the saved skip connections.
- The middle block at 7x7 has the only attention layer.
- The up path upsamples with `F.interpolate`, concatenates the skip (`torch.cat`), and runs a ResBlock. The channel counts in `up2` (`base * 4`) and `up1` (`base * 3`) include the skips.
- Study A's `repaint_schedule` and `repaint` are the same algorithm as in part 6, written as one function instead of a chunked pair.

# Running the demo on your own computer

`demo_local.py` is the Gradio demo from the colour notebook (section 13) as a normal Python script, so it runs without Colab. The code is copied from the notebook cells, so results match.

## 1. Get the three files

The Colab run saved them to Google Drive, in `MyDrive/repaint_color` (the colour project). Download these three into one folder called `demo_files` next to where you run the script:

| File | Drive location | Size |
|---|---|---|
| `ddpm_color.pt` | `checkpoints/` | 142 MB |
| `classifier_color.pt` | `checkpoints/` | 5 MB |
| `products_64.pt` | `data/` | 313 MB |

## 2. Install

```
pip install torch torchvision gradio opencv-python-headless lpips scikit-image pandas tqdm matplotlib
```

The first run downloads the AlexNet weights that LPIPS uses, so you need an internet connection once.

## 3. Run

```
python demo/demo_local.py
```

Use `--files PATH` if the three files are somewhere else. Your browser opens the app. Add `--share` to get a public link.

It picks the fastest device it finds: NVIDIA GPU, then Apple GPU (Mac), then CPU. Use `--device cpu` (or `mps`, `cuda`) to force one.

## 4. Check it first

```
python demo/demo_local.py --check
```

This runs a short self-test with your real files and exits without opening the app. It prints three checks and saves `demo_files/check.png`:

1. The U-Net gives the same output on the CPU and on the chosen device. The largest difference should be below about 1e-3. If it is much bigger on the Apple GPU, run the demo with `--device cpu`.
2. The classifier test accuracy should print 91.71%, the number in the notebook. If it does not, the files are not the ones from the Colab run.
3. RePaint (r = 1) is run on six test images with rectangle stickers, and the visible pixels should come back unchanged (max change 0). Do not expect RePaint to win on every image: at r = 1 the gain over Navier-Stokes is small (about 0.5 dB on 100 images in our test, better on 59 of 100), so on six images it can lose on a few. Look at the picture.

Compare `check.png` with `figures/colour_qualitative_rectangle.png`. The random noise is not the same on a Mac as on the Colab GPU, so the fills will not match pixel for pixel. They should look similar in quality: sensible colours and texture continuing into the hole, with some soft blur at r = 1.

Tested on a MacBook Air (M4, 16 GB) with the real files: check 1 gave a difference of 7e-6, check 2 gave 91.71%, and the six-image r = 1 run took about 20 s. One image at r = 3 (the largest the demo offers) took about 22 s, and GPU memory stayed flat over repeated runs. Running a big batch (100 images, as in the notebook) ran out of GPU memory on that machine, but the demo only ever runs one image at a time.

On a Mac the script sets `PYTORCH_ENABLE_MPS_FALLBACK=1`, so any operation the Apple GPU lacks is handed to the CPU. Use a recent PyTorch (2.x) and macOS 13 or later.

## Using the app

- Pick a test image with the slider, or upload your own photo. A photo is centre-cropped to a square and shrunk to 64x64.
- Choose a generated sticker, or draw your own mask in the drawing box.
- Keep resamplings r at 1 for speed. Each step up from r = 1 adds roughly another full pass (r = 3 takes about three times as long). On a plain CPU, expect about half a minute per image at r = 1.
- Under the selected image the app shows the classifier's top three guesses. It only knows the 10 trained types, so a low percentage means do not trust the label.
- Tick "show the process while it runs" to watch RePaint work (it adds well under a second at r = 1). The strip shows snapshots from noisiest to finished. Top row: the model's guess for the whole image. Middle row: your real photo, noised to the same level. Bottom row: the two combined, with the real pixels kept outside the sticker, which is the line `x = mask * x_unknown + (1 - mask) * x_known`. The plot shows the noise level at each step. At r = 1 it is a straight line down. At r = 2 or 3 it has small teeth, because RePaint steps back up and denoises again. The right panel zooms in so the teeth are visible. The snapshots come from the real run, and the final image is identical to the one without the box ticked.
- The output shows Telea, Navier-Stokes and RePaint side by side with PSNR and LPIPS inside the hole. The fill is a plausible guess, not a faithful restoration.

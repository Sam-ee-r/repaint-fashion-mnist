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

It picks the fastest device it finds: NVIDIA GPU, then Apple GPU (Mac), then CPU.

## Using the app

- Pick a test image with the slider, or upload your own photo. A photo is centre-cropped to a square and shrunk to 64x64.
- Choose a generated sticker, or draw your own mask in the drawing box.
- Keep resamplings r at 1 for speed. Each step up from r = 1 adds roughly another full pass (r = 3 takes about three times as long). On a plain CPU, expect about half a minute per image at r = 1.
- The output shows Telea, Navier-Stokes and RePaint side by side with PSNR and LPIPS inside the hole. The fill is a plausible guess, not a faithful restoration.

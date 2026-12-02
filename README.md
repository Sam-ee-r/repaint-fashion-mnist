# Removing Stickers and Watermarks from Fashion Product Images with RePaint

**A Study of Resampling and Hallucination**

Generative AI course project, FAST NUCES Karachi, Fall 2026 (BCS-7A)

| Member | Roll No. |
|---|---|
| Sameer Rajani | 23I-0760 |
| Wania Fatima | 23K-0646 |

## What this is

Product photos often have a sticker, logo or watermark covering part of the item. We trained small diffusion models (DDPMs) from scratch, implemented the **RePaint** sampler on top of them, and compared it with classical OpenCV inpainting on three kinds of synthetic occlusion. The study runs on two datasets:

- **Study A:** Fashion-MNIST, 28x28 grayscale (a controlled benchmark)
- **Study B:** Fashion Product Images (Small), 64x64 colour product photos (closer to the real problem)

We wanted to answer three questions:

1. How do the number of resamplings and the jump length affect quality and sampling time?
2. How much of the classifier accuracy lost to occlusion does inpainting win back?
3. How often does the predicted class of an item change after inpainting (our hallucination proxy)?

Paper implemented: [RePaint: Inpainting Using Denoising Diffusion Probabilistic Models](https://openaccess.thecvf.com/content/CVPR2022/html/Lugmayr_RePaint_Inpainting_Using_Denoising_Diffusion_Probabilistic_Models_CVPR_2022_paper.html) (Lugmayr et al., CVPR 2022).

## Main results

**Study A: Fashion-MNIST (500 test images, clean accuracy 92.8%)**

| Mask | Method | PSNR in hole (dB) | SSIM | LPIPS | Classifier accuracy | Classes changed |
|---|---|---|---|---|---|---|
| rectangle | Navier-Stokes | 16.08 | 0.608 | 0.105 | 90.6% | 15 |
| rectangle | **RePaint** | **20.61** | **0.777** | **0.043** | 91.6% | 10 |
| irregular | Navier-Stokes | 13.66 | 0.536 | 0.188 | 85.8% | 43 |
| irregular | **RePaint** | **17.80** | **0.754** | **0.072** | 88.2% | **27** |
| thin | Navier-Stokes | 17.91 | 0.900 | 0.040 | 91.2% | 8 |
| thin | **RePaint** | **23.36** | **0.946** | **0.013** | **92.4%** | 3 |

**Study B: colour product photos (300 test images, clean accuracy 93.0%)**

| Mask | Method | PSNR in hole (dB) | SSIM | LPIPS | Classifier accuracy | Classes changed |
|---|---|---|---|---|---|---|
| rectangle | Navier-Stokes | 15.64 | 0.508 | 0.113 | 89.3% | 14 |
| rectangle | **RePaint** | **17.60** | **0.616** | **0.058** | 90.7% | 12 |
| irregular | Navier-Stokes | 15.37 | 0.584 | 0.167 | 83.3% | 37 |
| irregular | **RePaint** | **17.64** | **0.694** | **0.082** | 84.0% | 32 |
| thin | Navier-Stokes | 20.48 | 0.838 | 0.023 | 92.7% | 6 |
| thin | **RePaint** | **22.48** | **0.883** | **0.013** | 92.3% | 4 |

Bold means the difference from Navier-Stokes is clear in a paired bootstrap (95% interval excludes zero).

- RePaint beats classical inpainting on every image metric in both studies: about 4 to 5 dB PSNR on Fashion-MNIST and about 2 dB on colour photos, with LPIPS roughly halved.
- More resamplings help with diminishing returns (r = 2 is enough on colour photos). Jump length made no measurable difference (tested in Study A).
- The downstream gain is smaller. On Fashion-MNIST accuracy improves clearly only on thin masks and class changes drop clearly only on irregular masks. On colour photos no accuracy or class-change difference is clear with 300 images.
- Class changes grow with hole size for every method. On colour photos, with a quarter of the image hidden, RePaint changes classes about as often as the classical methods.

Full details are in the [project report](docs/Project_Report.pdf).

![Final comparison, Fashion-MNIST](figures/final_comparison.png)

![Colour product photos, irregular masks](figures/colour_qualitative_irregular.png)

## Repository layout

```
notebooks/   RePaint_Fashion_MNIST_GenAI_Project.ipynb   Study A, full notebook with saved outputs
             RePaint_Colour_Fashion_Products.ipynb        Study B, colour product photos
demo/        demo_local.py, README.md                     run the colour demo without Colab
data/        fashion-mnist/                              the four Fashion-MNIST .gz files
results/     CSV tables from the experiments (Study B files end in _color)
figures/     every figure from the notebook and report
docs/        Project_Report.pdf, Project_Proposal.pdf, viva_notes.md, presentation_outline.md, code_walkthrough.md
paper/       the RePaint paper
```

The CSVs in `results/` are taken from the tables the notebook printed, so values are rounded to 3 or 4 decimals.

## Running it

The notebook is written for Google Colab with a T4 GPU.

1. Open `notebooks/RePaint_Fashion_MNIST_GenAI_Project.ipynb` (Study A) or `notebooks/RePaint_Colour_Fashion_Products.ipynb` (Study B) in Colab and select a GPU runtime.
2. Run all cells top to bottom. It mounts Google Drive and saves checkpoints and CSVs to `MyDrive/repaint_project` (Study B: `MyDrive/repaint_color`), so a rerun skips work that is already done.
3. torchvision downloads Fashion-MNIST automatically. The copies in `data/` are the same files, if you want them offline (place them in `./data/FashionMNIST/raw/`).

Rough timings on a T4. Study A: about 30 minutes to train, 1 to 2 hours of experiments, RePaint at r = 3 about 0.85 s per image. Study B: about 47 minutes to train, about 2.5 hours of experiments, RePaint at r = 3 about 3.1 s per image. The colour dataset is downloaded from Hugging Face (`ashraq/fashion-product-images-small`) by its notebook.

Without retraining, the appendix cell at the end reloads the saved models from Drive.

## Demo

The demo also runs outside Colab: see [demo/README.md](demo/README.md) for `demo/demo_local.py`, which loads the saved checkpoints and launches the same app on your own computer.

Section 13 of each notebook launches a Gradio app. You pick a test image (or upload your own photo), use a generated mask or draw your own, set the resamplings r and jump length j, and compare mean fill, Telea, Navier-Stokes and RePaint side by side with their metrics.

The filled region is a plausible guess made by the model, not a faithful restoration of what was hidden.

## Model and training

- U-Net with 2.03M parameters: two resolution levels, residual blocks, sinusoidal time embedding, self-attention at 7x7
- Linear noise schedule (1e-4 to 0.02), T = 1000, noise-prediction MSE loss
- 30 epochs, batch 128, Adam (lr 2e-4), gradient clipping 1.0, EMA weights (0.999)
- Evaluation classifier: small CNN trained on clean images, 93.2% test accuracy

Study B uses an 8.83M-parameter U-Net with four resolution levels and attention at the two lowest, 40 epochs, batch 64, mixed precision, and a classifier with 91.7% test accuracy.

## References

1. A. Lugmayr et al. "RePaint: Inpainting Using Denoising Diffusion Probabilistic Models." CVPR 2022.
2. J. Ho, A. Jain, P. Abbeel. "Denoising Diffusion Probabilistic Models." NeurIPS 2020.
3. H. Xiao, K. Rasul, R. Vollgraf. "Fashion-MNIST." arXiv:1708.07747, 2017. MIT license.
4. Fashion Product Images (Small), public research dataset of store photos, used for coursework only. Check its licence before any commercial use.

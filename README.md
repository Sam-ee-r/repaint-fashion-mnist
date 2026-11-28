# Removing Stickers and Watermarks from Fashion Product Images with RePaint

**A Study of Resampling and Hallucination**

Generative AI course project, FAST NUCES Karachi, Fall 2026 (BCS-7A)

| Member | Roll No. |
|---|---|
| Sameer Rajani | 23I-0760 |
| Wania Fatima | 23K-0646 |

## What this is

Product photos often have a sticker, logo or watermark covering part of the item. We trained a small diffusion model (DDPM) from scratch on Fashion-MNIST, implemented the **RePaint** sampler on top of it, and compared it with classical OpenCV inpainting on three kinds of synthetic occlusion.

We wanted to answer three questions:

1. How do the number of resamplings and the jump length affect quality and sampling time?
2. How much of the classifier accuracy lost to occlusion does inpainting win back?
3. How often does the predicted class of an item change after inpainting (our hallucination proxy)?

Paper implemented: [RePaint: Inpainting Using Denoising Diffusion Probabilistic Models](https://openaccess.thecvf.com/content/CVPR2022/html/Lugmayr_RePaint_Inpainting_Using_Denoising_Diffusion_Probabilistic_Models_CVPR_2022_paper.html) (Lugmayr et al., CVPR 2022).

## Main results (500 held-out test images)

| Mask | Method | PSNR in hole (dB) | SSIM | LPIPS | Classifier accuracy | Classes changed |
|---|---|---|---|---|---|---|
| rectangle | Navier-Stokes | 16.08 | 0.608 | 0.105 | 90.6% | 15 |
| rectangle | **RePaint** | **20.61** | **0.777** | **0.043** | 91.6% | 10 |
| irregular | Navier-Stokes | 13.66 | 0.536 | 0.188 | 85.8% | 43 |
| irregular | **RePaint** | **17.80** | **0.754** | **0.072** | 88.2% | **27** |
| thin | Navier-Stokes | 17.91 | 0.900 | 0.040 | 91.2% | 8 |
| thin | **RePaint** | **23.36** | **0.946** | **0.013** | **92.4%** | 3 |

Bold means the difference from Navier-Stokes is clear in a paired bootstrap (95% interval excludes zero). Clean accuracy is 92.8%.

- RePaint beats classical inpainting on every image metric, by 4 to 5 dB PSNR.
- More resamplings help with diminishing returns. Jump length made no measurable difference.
- The downstream gain is smaller: accuracy improves clearly only on thin masks, and class changes drop clearly only on irregular masks.
- Class changes grow with mask size for every method, more slowly for RePaint.

Full details are in the [project report](docs/Project_Report.pdf).

![Final comparison](figures/final_comparison.png)

## Repository layout

```
notebooks/   RePaint_Fashion_MNIST_GenAI_Project.ipynb   full notebook with saved outputs
data/        fashion-mnist/                              the four Fashion-MNIST .gz files
results/     CSV tables from the experiments
figures/     every figure from the notebook and report
docs/        Project_Report.pdf, Project_Proposal.pdf
paper/       the RePaint paper
```

The CSVs in `results/` are taken from the tables the notebook printed, so values are rounded to 3 or 4 decimals.

## Running it

The notebook is written for Google Colab with a T4 GPU.

1. Open `notebooks/RePaint_Fashion_MNIST_GenAI_Project.ipynb` in Colab and select a GPU runtime.
2. Run all cells top to bottom. It mounts Google Drive and saves checkpoints and CSVs to `MyDrive/repaint_project`, so a rerun skips work that is already done.
3. torchvision downloads Fashion-MNIST automatically. The copies in `data/` are the same files, if you want them offline (place them in `./data/FashionMNIST/raw/`).

Rough timings on a T4: about 30 minutes to train the DDPM, then 1 to 2 hours for all the experiments. RePaint with r = 3 takes about 0.85 s per image.

Without retraining, the appendix cell at the end reloads the saved models from Drive.

## Demo

Section 13 of the notebook launches a Gradio app. You pick a test image, use a generated mask or draw your own, set the resamplings r and jump length j, and compare mean fill, Telea, Navier-Stokes and RePaint side by side with their metrics.

The filled region is a plausible guess made by the model, not a faithful restoration of what was hidden.

## Model and training

- U-Net with 2.03M parameters: two resolution levels, residual blocks, sinusoidal time embedding, self-attention at 7x7
- Linear noise schedule (1e-4 to 0.02), T = 1000, noise-prediction MSE loss
- 30 epochs, batch 128, Adam (lr 2e-4), gradient clipping 1.0, EMA weights (0.999)
- Evaluation classifier: small CNN trained on clean images, 93.2% test accuracy

## References

1. A. Lugmayr et al. "RePaint: Inpainting Using Denoising Diffusion Probabilistic Models." CVPR 2022.
2. J. Ho, A. Jain, P. Abbeel. "Denoising Diffusion Probabilistic Models." NeurIPS 2020.
3. H. Xiao, K. Rasul, R. Vollgraf. "Fashion-MNIST." arXiv:1708.07747, 2017. MIT license.

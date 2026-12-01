# Presentation outline

Speaking notes only, no slides. Timings add up to about 12 minutes plus a short demo. Cut from the end of the list under "If you are short on time". The split between speakers is a suggestion, change it freely. The presentation is the week after the Nov 29 submission, so confirm the slot length with the instructor.

## 1. The problem (1 min)
- Product photos often carry a sticker, logo or watermark over the item.
- We want to fill the hidden part so it looks natural. Two things matter: does it look right, and does it still show the same kind of item?
- The fill is a guess. If the guess changes what the item looks like, that is hallucination.

## 2. The paper (2 min)
- RePaint, Lugmayr et al., CVPR 2022.
- A diffusion model learns to turn noise into images. Normally it only generates.
- RePaint uses an ordinary trained model for inpainting with no retraining. At each denoising step the hole comes from the model and the visible part is copied from the real image, noised to the same level.
- Resampling: step the noise back up and denoise again so the fill blends with its surroundings. Parameters: r (how many times) and j (how far each jump goes).
- Say the key line out loud: `x = mask * x_unknown + (1 - mask) * x_known`.

## 3. What we built (1.5 min)
- Trained both DDPMs from scratch and wrote the RePaint sampler ourselves.
- Study A: Fashion-MNIST, 28x28 grayscale, 2.03M parameter U-Net, 30 epochs. A controlled benchmark.
- Study B: Fashion Product Images (Small), 64x64 colour, 10 article types, 8.83M parameter U-Net, 40 epochs. Closer to the real problem.
- Baselines: OpenCV Telea and Navier-Stokes, plus a mean fill.
- Three occlusions: rectangle, irregular blobs, thin strokes.

## 4. How we measured (1.5 min)
- Metrics inside the hole only: PSNR, SSIM, LPIPS. Reason: outside the hole every method returns the original.
- A classifier trained on clean images, used as a judge: how much lost accuracy is recovered, and how often the predicted class changes (our hallucination proxy).
- Paired bootstrap of RePaint minus Navier-Stokes, 2000 resamples. We call a difference "clear" only if the 95% interval excludes zero.

## 5. Results (4 min)
Show `figures/final_comparison.png` and `figures/colour_qualitative_irregular.png`.
- Image quality: RePaint wins everywhere. About 4 to 5 dB PSNR on Fashion-MNIST (rectangle 20.61 vs 16.08), about 2 dB on colour (rectangle 17.60 vs 15.64). LPIPS roughly halved.
- Resamplings: more r helps with diminishing returns, r = 2 is enough on colour. Jump length made no measurable difference (tested on Fashion-MNIST only).
- Downstream: smaller effect. Fashion-MNIST accuracy gain is clear only on thin masks, class-change drop only on irregular masks. On colour with 300 images nothing is clear.
- Hallucination: class changes grow with hole size for every method. At the largest colour holes RePaint changes classes about as often as the classical methods.
- Cost: about 0.85 s per image (A) and 3.1 s (B) at r = 3 on a Colab T4, much slower than the classical methods.

## 6. Demo (2 min, optional)
- Run `python demo/demo_local.py` on the laptop with r = 1 (about 1000 network calls per image). On the M4 MacBook Air one image at r = 3 took about 22 s, so r = 1 is the one to use live. Colab is not available (GPU quota), so run `--check` the day before and keep `demo_files/check.png` as a backup picture.
- Show: a test image with a generated sticker, then an uploaded photo, then a hand-drawn mask.
- Tick "show the process while it runs" for one run (r = 2 or 3 shows the zigzag in the noise plot). Point at the strip: static on the left, the item appears, and the middle row is the real photo noised to the same level. This is the key line made visible.
- Say plainly that the fill is a plausible guess, not what was really there.

## 7. Limits and close (1 min)
- Small images, masks we generated ourselves, no sticker detection, 300 images on colour so some differences are not separable from noise, slow sampling.
- Takeaway: RePaint gives clearly better-looking fills than classical inpainting, but a better-looking fill does not by itself make the item more recognisable, and at large holes it can change what the item appears to be.

## If you are short on time
Drop section 6, then the cost bullet, then the Study A or B details in section 3.

## Questions to expect
See `docs/viva_notes.md`. The likely ones: why no retraining, why r = 1 is worse than r = 3, how this differs from the paper (large models, T = 250, r = 10, j = 10), what "class changed" does and does not prove, why only 300 colour images.

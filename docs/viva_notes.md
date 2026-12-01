# Code viva sheet

`x0` real image, `mask` is 1 on hidden pixels and 0 on visible ones, `t` noise level from 0 (clean) to 999 (pure noise), `T = 1000`.

## The one idea

We train a plain DDPM on full images. It never sees a mask. At sampling time we run the normal denoising loop, and after every step we overwrite the visible pixels with the real image. Only the hole is left to the model:

```python
x = mask * x_unknown + (1 - mask) * x_known
```

- `x_unknown`: the model's one-step denoised guess for the whole image.
- `x_known`: the real image noised to the same level, `q_sample(x0, t_cur)`. At the last step it is `x0` itself, so visible pixels come back unchanged.
- `mask` takes the guess in the hole and the real pixels everywhere else.

The real image is noised because the model at level t only handles inputs at noise level t. A clean visible region next to a noisy hole is not something it was trained on.

**Resampling** means stepping the noise back up and denoising again. One pass can look fine locally but not match the surroundings. Going back up lets the hole adjust to the visible part several times.

## repaint_schedule(jump, resample)

Returns the timesteps to visit: 999, 998, ..., 0, then -1 for the clean image. A step down is a denoise, a step up is a noise step. Every `jump` steps going down, climb back up `jump` steps and denoise again, `resample - 1` extra times. `r = 1` never climbs: 1000 steps, 1000 network calls. `r = 3, j = 5` gives about 5000 steps, but only the down steps call the network (about 3000); up steps just add noise. So time grows roughly with r.

## repaint() and repaint_chunk()

Start `x` from pure noise. For each pair `(t_last, t_cur)` in the schedule:
- Down (`t_cur < t_last`): `x_unknown = p_sample_step(...)`, `x_known = q_sample(x0, t_cur)`, then the key line.
- Up: `x = sqrt(alpha_t) * x + sqrt(beta_t) * noise`, one forward noising step on the whole image.

Chunking only splits big batches for memory.

## UNet.forward(x, t)

Input: noisy image and its step `t`. Output: predicted noise, same shape as the image. `t` goes through a sinusoidal embedding and an MLP, and every ResBlock adds it after its first convolution. Study A: ResBlock at 28x28 (skip), stride-2 conv, ResBlock at 14x14 (skip), stride-2 conv to 7x7, then ResBlock, self-attention, ResBlock. Going up: upsample, concatenate the matching skip, ResBlock, twice. GroupNorm, SiLU, conv to 1 channel. Study B: same pattern with four levels. Skips carry fine detail past the bottleneck, attention links far-apart pixels.

## q_sample and ddpm_loss

```python
x_t  = sqrt(alpha_bar[t]) * x0 + sqrt(1 - alpha_bar[t]) * noise   # q_sample: jump straight to step t
loss = mse(model(x_t, t), noise)                                   # ddpm_loss: random t per image
```

Linear betas 1e-4 to 0.02. The network predicts the added noise. `p_sample_step` turns that into an estimate of `x0` (clamped to [-1, 1]), then the previous-step mean, and adds noise except at `t = 0`. Sampling uses EMA weights (0.999), which give smoother samples.

## masked_psnr

Both images to [0, 1], squared error only where `mask = 1`, divided by the number of hidden values, then `10 * log10(1 / mse)`. `mse` is clamped at 1e-10, so a perfect fill is 100 dB, not infinity. Hole only, because outside it every method returns the original pixels and a whole-image score would be inflated and nearly equal. SSIM and LPIPS are also taken inside the hole.

## Likely questions

- **Retrained for inpainting?** No. One unconditional DDPM, any mask at test time. That is the point of the paper.
- **Why is r = 1 worse than r = 3?** Fewer chances to adjust to the surroundings. More r helped with diminishing returns, r = 2 was enough on colour. Jump length made no measurable difference, tested on Fashion-MNIST only.
- **Difference from the paper?** The paper uses large models at 256x256, T = 250, r = 10, j = 10. We trained small models from scratch at 28x28 and 64x64 with T = 1000 and wrote the sampler ourselves.
- **What is "class changed"?** Of the images the classifier gets right when clean, the share whose class changes after inpainting. A proxy for hallucination, not proof. A blurry fill can also cause it.
- **What did you find?** RePaint beats Navier-Stokes on PSNR, SSIM and LPIPS in both studies (about 4 to 5 dB on Fashion-MNIST, about 2 dB on colour, LPIPS roughly halved). Downstream effects are smaller: accuracy gain clear only on thin masks and class-change drop clear only on irregular masks (Study A), nothing clear on colour with 300 images. At the largest colour holes RePaint changes classes about as often as the classical methods.
- **What does "clear" mean?** Paired bootstrap, 2000 resamples, of RePaint minus Navier-Stokes on the same images and masks. The 95% interval excludes zero.
- **Why 300 colour images?** Compute. RePaint takes about 3.1 s per image at r = 3 on a T4 (0.85 s on Fashion-MNIST) and the colour experiments took about 2.5 hours. The cost is that small accuracy differences cannot be separated from noise.
- **Limits?** Small images, masks we generated, no sticker detection, slow sampling, jump length tested on one dataset. The fill is a plausible guess, not a faithful restoration.

Numbers: clean accuracy 92.8% (A) and 93.0% (B). RePaint PSNR (rectangle, irregular, thin) A: 20.61 / 17.80 / 23.36, B: 17.60 / 17.64 / 22.48. Navier-Stokes A: 16.08 / 13.66 / 17.91, B: 15.64 / 15.37 / 20.48. U-Net 2.03M and 8.83M parameters, 30 and 40 epochs, 500 and 300 final images.

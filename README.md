# Adaptive KV-Edit

Training-free image editing on FLUX.1-dev that is robust to imprecise user masks.
[KV-Edit](https://github.com/Xilluill/KV-Edit) preserves the background by caching its keys and values,
but regenerates everything inside the user mask, so a rough mask (a box, or a mask drawn too large)
redraws background as well. This repository refines the user mask with FLUX's own edit-word attention
and tightens it over the denoising steps.

![Box-mask examples](assets/box_mask_examples.jpg)

*Box mask given to both methods. KV-Edit redraws the whole box; ours keeps the background outside the
edited object.*

## Method

1. **Inversion (KV-Edit).** Invert the source image and cache the background K/V at every step.
2. **Edit-word attention.** Run a few forward passes on the cached latents with the target prompt and
   record, over all blocks, how strongly each image token attends to the edit words → map `A`.
3. **Fusion.** Score each 16×16 token as `s = w·M + (1−w)·A`, where `M` is the user mask. The user mask
   bounds the region; attention decides which parts of it are relevant.
4. **Loose→tight schedule.** At denoising step `i` the mask is `{s > τ_i}`, with `τ` rising over the
   steps: early steps regenerate the whole user mask so the edited object can form, later steps keep
   only high-score tokens. Tokens leaving the mask are reset to the inverted source latent.
5. **Hole filling.** Morphological closing of each step's mask, restricted to the user mask.
6. **Denoising (KV-Edit)** with the per-step mask.

Object removals use the user mask unchanged, as in KV-Edit. With a constant mask the pipeline is
bit-identical to KV-Edit (`tests/test_cpu_pipeline.py::test_matches_original_kvedit`).

## Results

**Setup.** 100 PIE-Bench images (10 per category), disjoint from the 20 images used to tune the
controller ([configs/tuned.yaml](configs/tuned.yaml)). Each image is edited with four masks: the
ground-truth mask (*clean*), eroded by 24 px (*too small*), dilated by 24 px (*too big*), and its
bounding box (*box*). Background metrics are computed outside the ground-truth edit region (PnPInversion
protocol; style edits have no background and are excluded); CLIP score is on the edited region.
KV-Edit settings: 28 steps with 4 skipped, guidance 1.5 / 5.5, FP8 weights. KV-Edit with clean masks
reaches 35.66 dB PSNR here (35.87 dB in the paper, 620 images).

**KV-Edit → ours**

| Mask | PSNR ↑ | LPIPS ×10³ ↓ | SSIM ×10² ↑ | CLIP edited ↑ |
|---|---|---|---|---|
| clean | 35.66 → **36.00** | 8.04 → **7.56** | 96.47 → **96.61** | 22.50 → 22.32 |
| too small | 37.43 → **37.45** | 6.31 → **6.29** | 96.83 → **96.84** | 21.29 → 21.20 |
| too big | 28.76 → **30.05** | 25.25 → **19.40** | 94.39 → **95.20** | 22.77 → 22.60 |
| box | 27.22 → **29.06** | 48.59 → **32.03** | 91.46 → **93.54** | 22.96 → 22.73 |

Background preservation improves under every mask condition (Wilcoxon signed-rank on per-image PSNR,
p < 0.01), most with rough masks; the edit score is 0.1–0.2 lower.

**Ablation** (mean over the four mask conditions)

| Variant | PSNR ↑ | LPIPS ×10³ ↓ | CLIP edited ↑ | Edits ≥ 1 dB worse than KV-Edit |
|---|---|---|---|---|
| KV-Edit | 32.27 | 22.05 | 22.38 | – |
| Attention only (no user mask) | 31.57 | 26.46 | 21.68 | 134 |
| + Fusion with user mask | 33.41 | 15.46 | 21.98 | 4 |
| + Loose→tight schedule | 33.25 | 15.88 | 22.21 | 0 |
| + Hole filling (ours) | 33.14 | 16.32 | 22.21 | 0 |

Fusion gives the background gain; the schedule restores edit strength and removes broken edits. Hole
filling removes small holes in the refined mask that left patches of the original image in the output.

![Mask conditions](assets/mask_conditions.jpg)

*One image under the four mask conditions: input mask, edit-word attention, refined mask, and results.*

## Setup

```bash
git clone --recursive https://github.com/lunar11-08/adaptive-kvedit && cd adaptive-kvedit
conda create -n akv python=3.10 -y && conda activate akv
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
huggingface-cli login              # accept the FLUX.1-dev license first
python scripts/convert_fp8.py      # one-time: FLUX.1-dev -> FP8 checkpoint (~12 GB)
pytest tests -q                    # CPU, ~10 s
```

PIE-Bench ([PnPInversion](https://github.com/cure-lab/PnPInversion)) goes in
`data/PIE-Bench_v1/{mapping_file.json, annotation_images/}`.

The defaults target a single 16 GB GPU: FP8 weights, cached prompt embeddings, and the KV cache spilled
to disk (~17 GB per 512 px image). On a larger GPU use
`--set backbone.precision=bf16 backbone.feature_store=ram`.

## Usage

```bash
# demo: mark edit words with brackets, e.g. "a [dog] on a sofa"
python demo/app.py --set @configs/tuned.yaml

# benchmark: 100 test images x 4 mask conditions, then metrics
python scripts/run_batch.py --out runs/test --methods kvedit fused_sched \
    --noise none erode dilate box --set @configs/tuned.yaml
python scripts/compute_metrics.py --run runs/test --device cuda
python scripts/comparison.py runs/test/metrics.csv

# ablation variants: attn (attention only), fused (no schedule)
python scripts/run_batch.py --out runs/ablation --methods attn fused \
    --noise none erode dilate box --set @configs/tuned.yaml

# controller tuning on the dev split (CPU, uses saved attention maps)
python scripts/run_batch.py --out runs/dev --split dev --limit 20 --noise none erode dilate box
python scripts/tune_controller.py --run runs/dev
```

## Limitations

- The refined mask is a subset of the user mask: masks that are too small are not corrected.
- Style edits are mostly not applied: style words do not attend to one region, so most of the subject
  is trimmed.
- Attention concentrates on the object centre; thin parts (arms, sleeves) can be trimmed.
- Speckled attention on large masks can leave small patches of the original image.
- Masks are built on the 16×16 token grid, which can leave a faint blocky seam on flat backgrounds.

## Acknowledgements

Built on [KV-Edit](https://github.com/Xilluill/KV-Edit) (Zhu et al., ICCV 2025) and
[FLUX.1-dev](https://github.com/black-forest-labs/flux); evaluated on PIE-Bench
([PnPInversion](https://github.com/cure-lab/PnPInversion), Ju et al., ICLR 2024).

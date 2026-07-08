# Sprite DDPM — Google Colab notebooks

Train and sample a tiny DDPM (denoising diffusion model) on the 16×16 sprites
dataset, on a free Colab GPU.

## Files

| File | What it is |
|------|------------|
| `diffusion_utils.py` | All the shared code: U-Net, noise scheduler, sprites dataset loader, EMA, sampling, plotting. **Single source of truth** — both notebooks import it. |
| `01_train_sprites.ipynb` | Trains the model and saves a checkpoint to Drive. |
| `02_sample_sprites.ipynb` | Loads a checkpoint and generates new sprites (grid + "watch one emerge"). |

You also need the dataset (not included here):
- `sprites_1788_16x16.npy` — images, shape `(89400, 16, 16, 3)` uint8
- `sprite_labels_nc_1788_16x16.npy` — one-hot labels, shape `(89400, 5)` over `[hero, non-hero, food, spell, side-facing]` (only needed to filter to one class)

## Setup on Google Colab

1. Create a folder in your Google Drive named **`diffusion-workshop`** under *My Drive*.
2. Upload these four files into it:
   - `diffusion_utils.py`
   - `01_train_sprites.ipynb`
   - `02_sample_sprites.ipynb`
   - `sprites_1788_16x16.npy`
   - `sprite_labels_nc_1788_16x16.npy`
3. Open `01_train_sprites.ipynb` in Colab (right-click → Open with → Google Colaboratory).
4. **Runtime → Change runtime type → GPU**, then **Runtime → Run all**.
   - The first cell mounts your Drive (approve the popup).
   - It trains on the **hero** class by default (`ONLY_CLASS = 'hero'`), saving a
     checkpoint every epoch to `MyDrive/diffusion-workshop/sprites_hero/`.
5. Open `02_sample_sprites.ipynb`, set `TASK_NAME = 'sprites_hero'`, **Run all** to
   generate sprites from the checkpoint.

> If your Drive folder isn't `MyDrive/diffusion-workshop`, edit `PROJECT_DIR` in the
> Setup cell of each notebook.

## Choosing what to train on

In `01_train_sprites.ipynb`, the Config cell:

```python
ONLY_CLASS = 'hero'   # 'hero' | 'non-hero' | 'food' | 'spell' | 'side-facing' | None (= all 89,400)
tp['num_epochs'] = 60 # 15-20 for a quick test; 60+ for quality
USE_EMA = True        # EMA weights sample noticeably cleaner
```

Class counts: spell 35,000 · non-hero 32,400 · hero 8,000 · side-facing 8,000 · food 6,000.
A single coherent class (e.g. `hero`) gives the cleanest, most recognizable samples.

## Outputs

Training writes to `MyDrive/diffusion-workshop/<task_name>/`:
- `ddpm_ckpt.pth` — raw weights
- `ddpm_ema.pth` — EMA weights (sampler prefers these)

## Running locally instead of Colab

The notebooks detect when they're not on Colab and skip the Drive mount —
`PROJECT_DIR` falls back to the current working directory. Put the `.npy` files
next to the notebooks and run normally. On an Apple-Silicon Mac it uses the MPS
GPU automatically.

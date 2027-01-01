# ShipDraft

[中文说明](README.md)

ShipDraft estimates vessel draft from a cropped draft scale. The RF-DETR-Seg Nano model uses **512 × 256** images (height × width) for training and inference. All 60 queries share a two-layer decoder and predict a class, box and instance mask. The [structure-constrained reader](shipdraft/algorithm.py) estimates draft in metres from character boxes and the water mask in the original image coordinates.

## Layout

- [shipdraft/](shipdraft/) contains the main [vision model](shipdraft/vision/), data loader, training, inference, evaluation and reading algorithm.
- [archive/](archive/) holds separate implementations of comparisons and ablations. Put new variants here to keep the main model independent.
- [checkpoints/](checkpoints/README.md) holds local initializers and selected weights. Each experiment writes to a separate directory under `runs/`.
- `shipdetr/` provides region localization. `tools/`, `tests/` and `docs/` hold utilities, tests and local documentation.

## Setup

Use Python 3.11 or newer in the `draftformer` environment. Install a compatible PyTorch and torchvision pair for your CUDA version before installing the remaining dependencies. Training and benchmark evaluation use a BF16-capable CUDA device. Crop prediction also supports CPU. The vision model runs locally without an RF-DETR checkout or package.

```bash
conda run -n draftformer python -m pip install -r requirements.txt
```

The default training initializer is `checkpoints/pretrained/rf-detr-seg-nano.pt`. Prediction and evaluation load `checkpoints/draft_perception_seg.pt`. Each command accepts its own `--weights` override. See [checkpoints](checkpoints/README.md) and [third-party notices](THIRD_PARTY.md).

## LabelMe data

The default root is `~/data/shipdraft`. Pass the parent of both datasets to `--data`. Each image has a same-stem JSON file in the same directory.

| Directory | Images | Reference depths | Purpose |
| --- | ---: | ---: | --- |
| `MLT-VDR/train` | 966 | 908 | Visual training |
| `MLT-VDR/val` | 107 | 102 | Checkpoint selection |
| `MLT-VDR/test` | 45 | 44 | Public test |
| `PLC` | 889 | 889 | Reviewed Pinglu Canal test |

Keep every public image in its original split, including duplicates. Training and selection use only public visual annotations.

Use the original filename for `imagePath`, set `imageData` to `null`, and store coordinates in original pixels. Use `rectangle` for characters `0 1 2 3 4 6 8 M` and `polygon` for `water`. Training fills each character rectangle independently. The top-level field `"draft depth"` stores a number in metres or `null` for missing ground truth.

The reviewed pairs in `PLC/` label the whole-metre mark `M` as `0`. Box and mask metrics count both as `0` and record the mapping in `character_aliases`. The draft reader and saved NPZ files retain the original predictions. Public data and legacy `PLC/test/` score the two glyphs separately. The legacy layout uses `source_split` to preserve evaluation order. Keep only one PLC layout per data root.

[The one-time converter](shipdraft/convert.py) reads the legacy annotations and depth tables. Routine loading only needs the image and JSON pairs.

## Structure-constrained reading

The [reader](shipdraft/algorithm.py) expects a roughly upright two-character metric scale descending by 0.2 m per row. Tick `k` has value `k / 5` metres. Its left character is `k // 5` and its right character is `M2468[k % 5]`, with `0` equivalent to `M` on the right. The range is 0.2 to 9.8 m. The detector retains its original vocabulary.

Rows are grouped by vertical position and character height. A nearby weak character can complete an existing row. Dynamic programming aligns the observed characters to descending ticks, using local row spacing to estimate missing intervals. Tied paths return `ambiguous_scale`. Interpolated rows never vote or enter the local depth fit. A single row requires a pitch estimate of 1.3 character heights. A consistently misread metre column or a strongly rotated scale can still produce a large error.

Evaluation writes `scales` to each record in `readings.json`. Prediction exports `predicted_scales` in LabelMe JSON. Each row includes the original and decoded characters, value in metres, pixel centre and an interpolation flag. Original detections retain their predicted labels.

To compare against the [archived grid reader](archive/reading_v7/) on a previous evaluation cache, run the following command. It checks the original readings, separates coverage changes from paired errors and times both CPU readers in alternating order without model inference or disk I/O.

```bash
conda run -n draftformer python -m archive.reading_v7.compare \
  --cache runs/baseline_20270101 --output runs/reading_comparison --repeats 7
```

## Run from the repository root

```bash
conda run -n draftformer --no-capture-output python -m shipdraft.train \
  --output runs/seg_nano_120 --epochs 120 --batch 16 --evaluate

conda run -n draftformer --no-capture-output python -m shipdraft.evaluate \
  --weights runs/seg_nano_120/best.pt

conda run -n draftformer python -m shipdraft.predict --input ~/data/shipdraft/MLT-VDR/test
conda run -n draftformer python -m unittest discover -s tests -v
```

The training run stores the plan, data manifest, history, `last.pt` and `best.pt`. Add `--resume` with the original settings and `--output` directory to resume. The selection score averages validation character box AP and water IoU. With `--evaluate`, both tests run after selection. Evaluation writes `summary.json` and per-image results under `test/` and `field/`. Reading errors use successful predictions with ground truth. Coverage uses all samples with ground truth.

Prediction accepts an image or directory. Use `--output-dir` to override the timestamped run directory. Outputs include JPEG previews, NPZ instance arrays with query IDs and LabelMe JSON with `predicted_depth_m` and `reading_status`.

[Comparison experiments](archive/comparison/README.md) have separate entry points. Region localization and older tools can require additional dependencies such as Detectron2. The DraftFormer-specific visualization tools require the historical model and configuration.

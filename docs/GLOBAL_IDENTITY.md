# Cross-camera identity demo

Detects people in several videos, tracks them within each camera, groups tracks
into shared identities, stores runs in SQLite and shows them in a dashboard.

## Pipeline

1. Faster R-CNN R50 FPN v2 (pretrained) detects people.
2. An IoU tracker builds camera-local tracks.
3. OSNet x0.25 or HSV histograms describe each track.
4. Average-linkage clustering groups tracks. Two separate boxes seen in the same
   frame of one camera are never merged.

## Run

    python scripts/run_pipeline.py run --model osnet --device cuda --checkpoint <weights.pth>
    python scripts/run_pipeline.py score --model osnet --labels <labels.csv>
    streamlit run dashboard_global.py

## Data

Three MEVA clips (bus G506, G508, G509, 2018-03-11 16:20), https://mevadata.org,
CC BY 4.0. Videos, weights, crops and databases are not part of this repository.

## Results

One clip, hand-labelled tracks, scored over same-person pairs (OSNet):

| Pairs | Precision | Recall |
|---|---|---|
| Cross-camera | 0.71 | 0.67 |
| All | 0.46 | 0.56 |

This is a small demo sample, not a benchmark. The threshold was not tuned on
separate data.

## Limitations

- People who hide each other in a group are missed or split into several tracks.
- Appearance matching depends on clothing.
- Matches are estimates and need human confirmation.
- Usage terms of the MSMT17-trained OSNet weights are not cleared.

## Silhouettes

`--silhouettes` swaps the detector for Mask R-CNN R50 FPN v2 and the dashboard
highlights each person's outline. On the same labelled boxes, matching was about
the same as with box detection, so this is a display improvement.

`--mask-crops` (hide the background before matching) is experimental and off by
default: it lowered cross-camera precision and recall on this clip.

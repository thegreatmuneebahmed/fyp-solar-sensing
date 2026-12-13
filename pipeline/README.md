# Study pipeline

Run the scripts from inside this folder; their paths are relative. The imagery is
not in the repository and belongs in `Image Dataset/Dataset/<year>/`.

```bash
pip install -r requirements.txt
```

| Order | Script | What it does |
| --- | --- | --- |
| 1 | `step2_sample_and_prelabel.py` | Picks 150 images and pre-labels them |
| 2 | `step8_mine_hard_examples.py` | Picks 75 difficult images for a second labelling round |
| 3 | `step4_train_model.py` | Trains YOLO11m-seg (set `ROBOFLOW_API_KEY`) |
| 4 | `step5_detect_all_2550.py` | Sliced detection on all 2,550 images |
| 5 | `step6_lstm_temporal_model.py` | Bidirectional LSTM refinement and LSTM forecast |
| 6 | `step7_generate_annotated_images.py` | Draws the detections on the captures |

`step6_temporal_postprocess.py` is an earlier rule-based refinement, kept for
reference.

`results/` holds the saved outputs of the study run, `KMLs/` the grid and area
boundary, `imagery_download/` the Earth Engine download scripts, and `notebooks/` the YOLO11 and model comparison notebooks.

`hayatabad_training/` holds the two LSTM checkpoints saved by step 6. To rebuild the
web app's study files from the saved results, run this from the repository root:

```bash
python3 scripts/export_study.py pipeline/results
```

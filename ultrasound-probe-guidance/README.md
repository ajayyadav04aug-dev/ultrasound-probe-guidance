# Ultrasound probe guidance

Predict how an ultrasound probe moves over the next second from B-mode frames.
Offline imitation learning. **Research only, not for clinical use.**

## Data
`Ultrasound/balgrist/ultrabones_lerobot_dataset_full_3_synthetic_robot_2` from
[Open-H-Embodiment](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment), CC BY 4.0.
Credit: Yunke Ao, Luohong Wu, Philipp Fuernstahl (Ultrabones100k, arXiv:2502.03783).
18 cadaver scans (about 0.36 h), one expert, freehand. **The robot state is synthetic.**

## Run on Kaggle (free GPU)
1. Push this folder to GitHub.
2. Import `notebooks/02_train_kaggle.ipynb` into Kaggle and set your username.
3. Settings: Accelerator = GPU T4 x2 (one is used), Internet = On.
4. Run all. Training resumes from `last.pt` if the files are still there.

## Method
- Baseline: pretrained ResNet-18 on one frame.
- Temporal: ResNet-18 + small transformer, 4 past frames, predicts 4 future actions.
- Compared against "don't move" and "mean motion".
- Split by whole scan. Best epoch picked on validation, numbers reported on test.
- Stop rule: refuse frames far from all training frames.

## Results
Test set: 3 held-out scans (12 used for training, 3 for validation), one random seed.
The target is the probe's motion over the next second.

| Method | Translation error (mm) | Rotation error (deg) |
|---|---|---|
| Don't move | 25.34 | 3.13 |
| Mean motion | 25.50 | 3.14 |
| ResNet-18 baseline | 17.29 | 3.45 |
| Temporal transformer | 19.79 | 3.34 |

**Findings**
- Compared with not moving, translation error is 32% lower for the ResNet-18
  baseline and 22% lower for the temporal transformer.
- Neither model improves rotation: error is about 10% higher for the baseline
  and 7% higher for the temporal model.
- The added complexity of the temporal model did not improve test translation.
- Training loss kept falling while validation error stopped improving,
  which suggests overfitting on this small dataset.

**Sensitivity**
An earlier run with a different rotation conversion gave 16.86 mm for the temporal
model, against 19.79 mm here. Swings this large suggest the results are unstable,
and several seeds are needed before ranking the two models.

**Caveats**
- Only 3 test scans and one seed.
- Scans from the same cadaver may appear in both training and test.
- Rotations are stored as Euler angles. Radians and "xyz" order are assumed,
  as are metres for position.
- The robot state is synthetic, and this is offline evaluation only.

## Limitations
- Very small test set, so numbers will vary with the split. Try several seeds.
- Scans are split by episode. Specimen IDs are not used, so the same cadaver may appear in train and test.
- One operator; freehand motion may not be predictable from images alone.
- The demo repeats one frame for the temporal model; use the baseline for single images.

## Test the code without downloading data
    python tests/make_fake_data.py /tmp/fake
    python -m src.train --data /tmp/fake --epochs 1 --no-pretrained --config configs/smoke.yaml --out /tmp/runs
    python -m src.train --data /tmp/fake --model temporal --epochs 1 --no-pretrained --config configs/smoke.yaml --out /tmp/runs
    python -m src.evaluate --data /tmp/fake --runs /tmp/runs --results /tmp/res

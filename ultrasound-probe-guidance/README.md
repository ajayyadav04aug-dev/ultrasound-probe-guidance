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
Paste `results/table.md` here after training.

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

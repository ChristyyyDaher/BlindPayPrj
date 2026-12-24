# BlindPay

Christy Daher and Ghid Chebly.

BlindPay is a student prototype for recognizing Lebanese pound banknotes of 5,000, 10,000,
20,000, 50,000, and 100,000 LBP, and US dollar banknotes of $1, $5, $10,
$20, $50, and $100. It also detects when no banknote is present. It can speak results and keep
separate currency totals. It is **not a guaranteed financial recognition system**;
its predictions can  be wrong and must not be used as proof of value.

The banknote photos in this project were captured in real life. The NO_BANKNOTE folder contains GPT-generated scenes, created to add variety to the backgrounds used for the no-banknote class.

## Launch the application

On Windows, use desktop Python 3.12 or 3.13 with Tkinter support. From PowerShell
in the project directory:

```powershell
cd C:\BlindPay
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

`main.py` opens the GUI and automatically finds the included deployment
checkpoint under `results/`. No training or dataset preparation is needed to
run the supplied model. To select a checkpoint explicitly:

```powershell
.\.venv\Scripts\python.exe interface.py --checkpoint "results\run_20261223_134520_870106\deployment.pt"
```

The application needs a local desktop session. Webcam scanning needs a working
camera and OpenCV; uploading a photo does not need a webcam. Speech uses the
available system voice engine and reports when it cannot start.

## GUI instructions

The current GUI displays shortcut keys on the buttons. Tab moves focus; Enter or
Space activates the focused button. The visible actions are:

1. **Scan Banknote (1 second)** captures a camera frame and freezes it for review.
2. **Confirm & Count** adds the pending result once. **Retry Scan** returns to the
   live preview.
3. **Upload Photo** recognizes a saved photo and makes a detected amount available
   for confirmation.
4. **Repeat Result** repeats the last result. **Read Totals** speaks the separate
   USD and LBP totals. **Reset Totals** asks before clearing them. **Voice Help**
   reads instructions. **Exit** closes the app.

Recognition alone does not add money. Confirming the same pending result twice
does not count it twice, but deliberately rescanning or reuploading the same
physical note can count it again. The app does not identify individual notes.

The included checkpoint is `mobilenet_plain_seed1`; its validation-selected
confidence threshold is **60.736%** (`0.6073635220527649`). Validation performance
does not guarantee test-set or real-world accuracy. Softmax confidence is not a
reliability guarantee.

### Application screenshot

This screenshot shows the application launched with the included checkpoint.
![BlindPay desktop application with the deployment checkpoint loaded](report/blindpay_gui_screenshot.png)

## Dataset and experiment reproduction

The repository includes `data/raw/` (1,113 photos) and the frozen group-disjoint
split in `data/manifest.csv`: 629 training, 242 validation, and 242 test images.
All photos from a declared physical-note group stay in a single split. See
[DATASHEET.md](DATASHEET.md) for collection details, counts, and limitations.

To obtain the data with this project, clone or download the complete repository
including `data/raw/` and `data/manifest.csv`; the dataset is not fetched by the
training command. Keep the supplied manifest to reproduce the reported split.
After installing dependencies as above, run:

```powershell
.\.venv\Scripts\python.exe main.py train
```

The default `configs/full_experiment.json` runs seeds 0, 1, and 2 for the
histogram baseline, MobileNetV2 without augmentation, and MobileNetV2 with
augmentation. It uses 24 epochs, 224-pixel images, batch size 16, learning rate
0.0001, balanced physical-group sampling, and augmentation probability 0.4.
Results are written to a new timestamped directory in `results/`. The first
training run may download pretrained MobileNetV2 weights. `main.py prepare` is
for a new dataset; it will not overwrite the existing manifest.

The reported experiment ran on an **NVIDIA A40 using CUDA and PyTorch** (Python
3.12.3, PyTorch 2.8.0 and torchvision 0.23.0, CUDA 12.9 build). Mixed precision,
RAM image caching, and two CPU threads were enabled. On another machine, CUDA is
used when available and CPU is supported, but speed and numerical results may
differ. The complete server package freeze is retained in the experiment output.

## Completed experiment

Reported measurements come from
`results/run_20261223_134520_870106/` and are mean accuracy Â± sample standard
deviation over three seeds on the same fixed split.

| Model | Clean test | Difficult test |
| --- | ---: | ---: |
| Color-histogram baseline | 9.02% Â± 0.00 | 5.83% Â± 0.00 |
| MobileNetV2 without augmentation | 87.43% Â± 1.71 | 83.06% Â± 1.27 |
| MobileNetV2 with augmentation | 89.07% Â± 0.47 | 85.28% Â± 0.96 |

Augmentation improved difficult-test accuracy by 2.22 percentage points; the
five-point hypothesis was not met. Repeated seeds measure training variability
on this fixed split, not uncertainty over new banknotes or users.

Deployment selection used validation-only correct monetary announcements, then
fewer wrong announcements, then validation accuracy. The selected threshold
produced 9 wrong announcements among 186 validation announcements (4.84%),
13/102 on clean test (12.75%), and 9/91 on difficult test (9.89%). These results
are dataset measurements, not real-world guarantees.

A report PDF is not included in the current repository. The `report/` directory
contains `error_examples.png` and the application screenshot above.

## Source map

| File or directory | Purpose |
| --- | --- |
| `main.py`, `experiment.py` | Commands and experiment orchestration |
| `data_prep.py`, `dataset.py` | Labels, fixed group split, image loading/cache |
| `augmentations.py`, `models.py` | Transformations, classifiers, training |
| `evaluator.py` | Metrics, threshold selection, figures |
| `app.py`, `interface.py` | Recognition, speech, counting, desktop GUI |
| `configs/`, `tests/` | Default settings and regression tests |
| `data/`, `results/`, `report/` | Dataset, experiment evidence/model, images |

## References

- [Torchvision MobileNetV2](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v2.html)
- [PyTorch automatic mixed precision](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)
- [Cash Reader](https://cashreader.app/)
- [BankNote-Net paper](https://arxiv.org/abs/2204.03738)
- [pyttsx3](https://github.com/nateshmbhat/pyttsx3)






# BlindPay dataset datasheet

## Composition and provenance

The final dataset contains **1,113 images in 12 classes**: 11 Lebanese pound and US dollar denomination classes plus `NO_BANKNOTE`. It contains **629 training, 242 validation, and 242 testing images**. The frozen manifest and dataset inventory agree on these totals. The original source directory held 1,206 files: 1,113 image files and 93 empty `.gitkeep` placeholders. The placeholders were not photographs and were excluded; all 1,113 images are represented in the manifest.

The photographs were collected primarily by **Christy Daher and Ghid Chebly**, with some help from Jawad Chebly. The team reports using a laptop camera, an iPhone 11, an iPhone 13 Pro, and an iPhone 15. The photographs were collected in **two different homes**. Exact capture dates and a mapping from individual photos to device or home were not recorded, so those details cannot be verified per image.

The photo collection includes indoor home settings and varied backgrounds, framing, lighting, and note presentation. These are visible characteristics of the supplied images, not a formal measurement of environmental diversity. The dataset does not include a recorded device/home label, so performance by device or location cannot be compared.

## Labels and counts

| Class | Photos | Groups | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| LBP_10000 | 90 | 9 | 50 | 20 | 20 |
| LBP_100000 | 92 | 9 | 50 | 21 | 21 |
| LBP_20000 | 90 | 9 | 50 | 20 | 20 |
| LBP_5000 | 92 | 9 | 51 | 20 | 21 |
| LBP_50000 | 90 | 9 | 50 | 20 | 20 |
| NO_BANKNOTE | 90 | 9 | 50 | 20 | 20 |
| USD_1 | 90 | 9 | 50 | 20 | 20 |
| USD_10 | 91 | 9 | 50 | 21 | 20 |
| USD_100 | 90 | 9 | 50 | 20 | 20 |
| USD_20 | 90 | 9 | 50 | 20 | 20 |
| USD_5 | 90 | 9 | 50 | 20 | 20 |
| USD_50 | 118 | 12 | 78 | 20 | 20 |

Totals: **1,113 images; 12 classes; 111 group identifiers; 629 training, 242 validation, and 242 testing images**. Nine groups are `NO_BANKNOTE` scenes; the other 102 are labelled banknote groups.

| Split | Clean | Difficult | Groups |
| --- | ---: | ---: | ---: |
| train | 309 | 320 | 63 |
| validation | 120 | 122 | 24 |
| test | 122 | 120 | 24 |

There are 551 clean and 562 difficult images overall. Test subsets contain 122 clean and 120 difficult images.

The dataset includes photographs of both the front and reverse sides of each banknote denomination, captured under clean and difficult conditions. The banknote side is not recorded as a separate classification label.

## Collection, labeling, and grouping

`clean` and `difficult` are manually assigned collection labels. `clean` identifies a comparatively clear, straightforward presentation of the note or empty scene. `difficult` identifies a less straightforward presentation, such as less favorable lighting, blur, rotation, folds, partial visibility, or a more distracting background. These labels are qualitative categories, not a measured severity score; no per-image rubric or inter-annotator agreement record is available. Training augmentation is separate from these original-image labels.

Banknote photos were grouped by intended physical banknote identity: images believed to show the same note share a group identifier within a denomination. `NO_BANKNOTE` images were grouped as scenes. Groups were kept wholly within one split to reduce leakage from repeated views of a note. Group identity was assigned by the team and was not independently verified; repeated physical notes placed under different identifiers could still cross splits. `USD_50` has 12 groups and more photos than other classes; the other classes have nine groups each.

The banknote images in this dataset are photographs captured in real life. The team states that the photographed banknotes and home settings belong to the team. Images in the `NO_BANKNOTE` folder are GPT-generated to add background/scene diversity for that class. Synthetic images are confined to `NO_BANKNOTE`; the banknote classes contain real photographs. GPT was used to generate the synthetic images. Per-image synthetic provenance was not recorded in the manifest. The team states it has ownership of the supplied material, but there is no separate written ownership, participant consent, or redistribution-permission record in the repository. The dataset is supplied with this project; inclusion here should not be interpreted as an open-data licence or permission for unrelated redistribution.

## Organization and processing

Paths follow `data/raw/CLASS/GROUP/CONDITION/photo`. Class, group, and condition are encoded in these paths. `data/manifest.csv` is the frozen manifest copied from the completed experiment. The split seed is 0; complete declared groups stay entirely within one split. The loader corrects EXIF orientation, converts to RGB, resizes to 224 x 224, and converts HWC uint8 into CHW float32 in [0,1]. Training-only augmentation applies fold masking, blur, brightness/contrast, noise, orientation, and crop effects independently with probability 0.4. Validation and test images receive no random augmentation. Cached originals remain separate from randomly transformed samples.

## Limitations

The dataset is small and comes from two homes and four reported camera types, with no image-level device or location metadata. The exact capture dates are unknown. It covers only the listed denominations and a limited set of indoor backgrounds and note conditions. `clean`/`difficult` judgments are subjective, group identity may contain errors, and synthetic no-banknote scenes may not represent real camera empty scenes. The held-out test set uses the same collection process and is not an independent deployment study. These data do not establish reliable recognition for new notes, users, devices, locations, counterfeit notes, or real financial use. No counterfeit detection, individual-note identity tracking, or currency conversion is implemented.

## Evidence

See `results/run_20261223_134520_870106/` for the frozen manifest, dataset inventory, split figures, error records, and measured results. `manual_visual_review.json` records visual observations of ten misclassifications; proposed causes are hypotheses, not causal evidence.



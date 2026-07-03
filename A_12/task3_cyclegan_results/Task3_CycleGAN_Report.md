# Task 3: Face-to-Painting Translation using CycleGAN

## Dataset and Training
- Face dataset: `A_12\archive (2)\img_align_celeba\img_align_celeba` (64 CelebA images used)
- Painting dataset: generated painterly unpaired set in `task3_cyclegan_results/synthetic_paintings` (64 images used)
- Image size: 64x64
- Epochs: 8
- Batch size: 4
- Device: CPU PyTorch

## Generated Painting Translation
The face-to-painting generator translates input faces into a painterly domain.
See `final_translation_grid.png`: row 1 contains real faces, row 2 contains
generated painted faces, and row 3 contains cycle-reconstructed faces.

## Evaluation
- Final generator loss: 7.5557
- Final discriminator loss: 0.4436
- Final cycle-consistency loss: 0.4658
- Final identity loss: 0.4456
- Held-sample cycle L1: 0.2354
- Held-sample identity L1: 0.2272
- Face-to-painting edge/structure correlation: 0.2560

The visual grid is the primary qualitative evaluation. Lower cycle and identity
losses indicate better preservation of facial layout, pose, and broad identity.
The edge/structure correlation is a lightweight quantitative proxy for whether
face boundaries, hairline, and eye/nose/mouth structure remain aligned after
translation.

## Role of Adversarial Loss
Adversarial loss pushes generated face-to-painting images to look like samples
from the painting domain. The painting discriminator rewards outputs with the
target domain's colors, contrast, texture, and brush-like statistics. The reverse
discriminator does the same for the painting-to-face generator.

## Role of Cycle-Consistency Loss
CycleGAN uses unpaired data, so there is no exact target painting for each face.
Cycle-consistency loss enforces `face -> painting -> face` and
`painting -> face -> painting` reconstruction. This discourages arbitrary
identity changes and helps preserve facial characteristics while still changing
the image style.

## Produced Files
- `final_translation_grid.png`
- `training_loss_curve.png`
- `training_history.csv`
- `generator_face_to_painting.pth`
- `generator_painting_to_face.pth`
- `Task3_CycleGAN_Report.md`

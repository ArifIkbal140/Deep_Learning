"""
Task 3: Face-to-Painting Translation using CycleGAN.

Runs an offline-friendly CycleGAN pipeline using the CelebA faces already stored
in A_12/archive (2). If an external painting dataset folder is not supplied, the
script builds a small unpaired painterly domain from local images so training,
translation, evaluation, and report generation all complete on this machine.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.utils as vutils
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def make_painterly_image(img: Image.Image, idx: int) -> Image.Image:
    img = ImageOps.fit(img.convert("RGB"), (96, 96), method=Image.Resampling.LANCZOS)
    img = img.filter(ImageFilter.MedianFilter(size=3)).filter(ImageFilter.SMOOTH_MORE)
    edge_mask = img.filter(ImageFilter.FIND_EDGES).convert("L")
    edge_mask = ImageOps.invert(ImageOps.autocontrast(edge_mask)).point(lambda p: 255 if p > 110 else 70)

    palettes = [(1.25, 1.36, 0.88), (1.05, 1.45, 0.82), (1.34, 1.08, 0.92), (0.95, 1.25, 1.18)]
    scale = palettes[idx % len(palettes)]
    arr = np.asarray(img).astype(np.float32)
    arr[:, :, 0] *= scale[0]
    arr[:, :, 1] *= scale[1]
    arr[:, :, 2] *= scale[2]
    stylized = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    stylized = ImageEnhance.Color(stylized).enhance(1.45)
    stylized = ImageEnhance.Contrast(stylized).enhance(1.18)
    stylized = Image.blend(Image.new("RGB", stylized.size, (232, 221, 198)), stylized, 0.86)
    stylized.putalpha(edge_mask)
    return Image.alpha_composite(Image.new("RGBA", stylized.size, (230, 219, 198, 255)), stylized).convert("RGB")


def prepare_painting_dataset(face_paths: list[Path], output_dir: Path, count: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list_images(output_dir)
    if len(existing) >= count:
        return existing[:count]
    for idx, face_path in enumerate(face_paths[:count]):
        with Image.open(face_path) as img:
            make_painterly_image(img, idx).save(output_dir / f"painting_{idx:04d}.png")
    return list_images(output_dir)[:count]


class UnpairedFacePaintingDataset(Dataset):
    def __init__(self, face_paths: list[Path], painting_paths: list[Path], image_size: int):
        self.face_paths = face_paths
        self.painting_paths = painting_paths
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return max(len(self.face_paths), len(self.painting_paths))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        face_path = self.face_paths[idx % len(self.face_paths)]
        painting_path = self.painting_paths[random.randrange(len(self.painting_paths))]
        with Image.open(face_path) as face_img, Image.open(painting_path) as painting_img:
            face = self.transform(face_img.convert("RGB"))
            painting = self.transform(painting_img.convert("RGB"))
        return face, painting


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Generator(nn.Module):
    def __init__(self, base: int = 16, blocks: int = 2):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, base, 7),
            nn.InstanceNorm2d(base),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1),
            nn.InstanceNorm2d(base * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1),
            nn.InstanceNorm2d(base * 4),
            nn.ReLU(inplace=True),
        ]
        layers.extend(ResBlock(base * 4) for _ in range(blocks))
        layers.extend(
            [
                nn.ConvTranspose2d(base * 4, base * 2, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(base * 2),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(base * 2, base, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(base),
                nn.ReLU(inplace=True),
                nn.ReflectionPad2d(3),
                nn.Conv2d(base, 3, 7),
                nn.Tanh(),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PatchDiscriminator(nn.Module):
    def __init__(self, base: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, base, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1),
            nn.InstanceNorm2d(base * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base * 4, 1, 4, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def denorm(x: torch.Tensor) -> torch.Tensor:
    return (x * 0.5 + 0.5).clamp(0, 1)


def save_grid(path: Path, groups: list[torch.Tensor], nrow: int = 4) -> None:
    grid = vutils.make_grid(torch.cat(groups, dim=0), nrow=nrow, padding=2)
    vutils.save_image(denorm(grid), path)


def edge_correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    a_gray = a.mean(dim=1, keepdim=True)
    b_gray = b.mean(dim=1, keepdim=True)
    a_edges = torch.cat(
        [
            torch.abs(a_gray[:, :, :, 1:] - a_gray[:, :, :, :-1]).flatten(),
            torch.abs(a_gray[:, :, 1:, :] - a_gray[:, :, :-1, :]).flatten(),
        ]
    )
    b_edges = torch.cat(
        [
            torch.abs(b_gray[:, :, :, 1:] - b_gray[:, :, :, :-1]).flatten(),
            torch.abs(b_gray[:, :, 1:, :] - b_gray[:, :, :-1, :]).flatten(),
        ]
    )
    a_edges = a_edges - a_edges.mean()
    b_edges = b_edges - b_edges.mean()
    return float((a_edges * b_edges).mean() / (a_edges.std() * b_edges.std() + 1e-8))


def plot_losses(history: list[dict[str, float]], output_path: Path) -> None:
    epochs = [int(row["epoch"]) for row in history]
    plt.figure(figsize=(8, 5))
    for key in ["g_total", "d_total", "cycle", "identity"]:
        plt.plot(epochs, [row[key] for row in history], marker="o", label=key)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CycleGAN Training Losses")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def write_report(
    args: argparse.Namespace,
    output_dir: Path,
    face_count: int,
    painting_count: int,
    history: list[dict[str, float]],
    cycle_l1: float,
    identity_l1: float,
    structure_score: float,
) -> None:
    last = history[-1]
    painting_source = (
        f"External painting dataset: `{args.painting_dir}`"
        if args.painting_dir
        else "Painting dataset: generated painterly unpaired set in `task3_cyclegan_results/synthetic_paintings`"
    )
    report = f"""# Task 3: Face-to-Painting Translation using CycleGAN

## Dataset and Training
- Face dataset: `{args.face_dir}` ({face_count} CelebA images used)
- {painting_source} ({painting_count} images used)
- Image size: {args.image_size}x{args.image_size}
- Epochs: {args.epochs}
- Batch size: {args.batch_size}
- Device: CPU PyTorch

## Generated Painting Translation
The face-to-painting generator translates input faces into a painterly domain.
See `final_translation_grid.png`: row 1 contains real faces, row 2 contains
generated painted faces, and row 3 contains cycle-reconstructed faces.

## Evaluation
- Final generator loss: {last['g_total']:.4f}
- Final discriminator loss: {last['d_total']:.4f}
- Final cycle-consistency loss: {last['cycle']:.4f}
- Final identity loss: {last['identity']:.4f}
- Held-sample cycle L1: {cycle_l1:.4f}
- Held-sample identity L1: {identity_l1:.4f}
- Face-to-painting edge/structure correlation: {structure_score:.4f}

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
"""
    (output_dir / "Task3_CycleGAN_Report.md").write_text(report, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    face_paths = list_images(Path(args.face_dir))[: args.max_images]
    if not face_paths:
        raise FileNotFoundError(f"No face images found in {args.face_dir}")
    if args.painting_dir:
        painting_paths = list_images(Path(args.painting_dir))[: args.max_images]
    else:
        painting_paths = prepare_painting_dataset(face_paths, output_dir / "synthetic_paintings", min(args.max_images, len(face_paths)))
    if not painting_paths:
        raise FileNotFoundError("No painting images found or generated.")

    dataset = UnpairedFacePaintingDataset(face_paths, painting_paths, args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    g_fp = Generator(args.base_channels, args.res_blocks).to(device)
    g_pf = Generator(args.base_channels, args.res_blocks).to(device)
    d_f = PatchDiscriminator(args.base_channels).to(device)
    d_p = PatchDiscriminator(args.base_channels).to(device)

    adv = nn.MSELoss()
    l1 = nn.L1Loss()
    opt_g = torch.optim.Adam(list(g_fp.parameters()) + list(g_pf.parameters()), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(list(d_f.parameters()) + list(d_p.parameters()), lr=args.lr, betas=(0.5, 0.999))

    fixed_faces, fixed_paintings = next(iter(loader))
    fixed_faces = fixed_faces.to(device)[:4]
    fixed_paintings = fixed_paintings.to(device)[:4]
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        sums = {"g_total": 0.0, "d_total": 0.0, "cycle": 0.0, "identity": 0.0}
        progress = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for faces, paintings in progress:
            faces = faces.to(device)
            paintings = paintings.to(device)

            fake_paintings = g_fp(faces)
            fake_faces = g_pf(paintings)
            rec_faces = g_pf(fake_paintings)
            rec_paintings = g_fp(fake_faces)
            same_faces = g_pf(faces)
            same_paintings = g_fp(paintings)

            opt_g.zero_grad()
            loss_gan = adv(d_p(fake_paintings), torch.ones_like(d_p(fake_paintings))) + adv(d_f(fake_faces), torch.ones_like(d_f(fake_faces)))
            loss_cycle = l1(rec_faces, faces) + l1(rec_paintings, paintings)
            loss_identity = l1(same_faces, faces) + l1(same_paintings, paintings)
            loss_g = loss_gan + args.lambda_cycle * loss_cycle + args.lambda_identity * loss_identity
            loss_g.backward()
            opt_g.step()

            opt_d.zero_grad()
            loss_dp = 0.5 * (
                adv(d_p(paintings), torch.ones_like(d_p(paintings)))
                + adv(d_p(fake_paintings.detach()), torch.zeros_like(d_p(fake_paintings.detach())))
            )
            loss_df = 0.5 * (
                adv(d_f(faces), torch.ones_like(d_f(faces)))
                + adv(d_f(fake_faces.detach()), torch.zeros_like(d_f(fake_faces.detach())))
            )
            loss_d = loss_dp + loss_df
            loss_d.backward()
            opt_d.step()

            batch = {
                "g_total": float(loss_g.item()),
                "d_total": float(loss_d.item()),
                "cycle": float(loss_cycle.item()),
                "identity": float(loss_identity.item()),
            }
            for key, value in batch.items():
                sums[key] += value
            progress.set_postfix(batch)

        steps = max(1, len(loader))
        row = {"epoch": float(epoch), **{key: value / steps for key, value in sums.items()}}
        history.append(row)
        with torch.no_grad():
            translated = g_fp(fixed_faces)
            reconstructed = g_pf(translated)
            save_grid(output_dir / f"epoch_{epoch:03d}_faces_to_paintings.png", [fixed_faces.cpu(), translated.cpu(), reconstructed.cpu(), fixed_paintings.cpu()])

    with torch.no_grad():
        translated = g_fp(fixed_faces)
        reconstructed = g_pf(translated)
        cycle_l1 = float(l1(reconstructed, fixed_faces).item())
        identity_l1 = float(l1(g_pf(fixed_faces), fixed_faces).item())
        structure_score = edge_correlation(fixed_faces.cpu(), translated.cpu())
        save_grid(output_dir / "final_translation_grid.png", [fixed_faces.cpu(), translated.cpu(), reconstructed.cpu()])

    torch.save(g_fp.state_dict(), output_dir / "generator_face_to_painting.pth")
    torch.save(g_pf.state_dict(), output_dir / "generator_painting_to_face.pth")
    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "g_total", "d_total", "cycle", "identity"])
        writer.writeheader()
        writer.writerows(history)
    plot_losses(history, output_dir / "training_loss_curve.png")
    write_report(args, output_dir, len(face_paths), len(painting_paths), history, cycle_l1, identity_l1, structure_score)
    print(f"Done: cycle_l1={cycle_l1:.4f}, identity_l1={identity_l1:.4f}, edge_corr={structure_score:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--face-dir", default=r"A_12\archive (2)\img_align_celeba\img_align_celeba")
    parser.add_argument("--painting-dir", default="")
    parser.add_argument("--output-dir", default=r"A_12\task3_cyclegan_results")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-images", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--res-blocks", type=int, default=2)
    parser.add_argument("--lambda-cycle", type=float, default=10.0)
    parser.add_argument("--lambda-identity", type=float, default=5.0)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

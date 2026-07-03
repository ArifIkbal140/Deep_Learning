import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


DEFAULT_IMAGE_DIR = Path("archive (2)") / "img_align_celeba" / "img_align_celeba"


def parse_args():
    parser = argparse.ArgumentParser(description="Task 1: DCGAN face generation on CelebA.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("task1_dcgan_results"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--noise-dim", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=30000)
    parser.add_argument("--sample-count", type=int, default=25)
    return parser.parse_args()


def load_and_preprocess(path, image_size):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32)
    return (image - 127.5) / 127.5


def make_dataset(image_dir, image_size, batch_size, max_images):
    image_paths = sorted(str(p) for p in image_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No jpg images found in: {image_dir}")

    if max_images and max_images > 0:
        image_paths = image_paths[:max_images]

    dataset = tf.data.Dataset.from_tensor_slices(image_paths)
    dataset = dataset.shuffle(min(len(image_paths), 10000), reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda path: load_and_preprocess(path, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset, len(image_paths)


def build_generator(noise_dim):
    model = keras.Sequential(
        [
            layers.Input(shape=(noise_dim,)),
            layers.Dense(4 * 4 * 512, use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),
            layers.Reshape((4, 4, 512)),

            layers.Conv2DTranspose(256, 4, strides=2, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),

            layers.Conv2DTranspose(128, 4, strides=2, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),

            layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.ReLU(),

            layers.Conv2DTranspose(3, 4, strides=2, padding="same", activation="tanh"),
        ],
        name="dcgan_generator",
    )
    return model


def build_discriminator(image_size):
    model = keras.Sequential(
        [
            layers.Input(shape=(image_size, image_size, 3)),
            layers.Conv2D(64, 4, strides=2, padding="same"),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),

            layers.Conv2D(128, 4, strides=2, padding="same"),
            layers.BatchNormalization(),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),

            layers.Conv2D(256, 4, strides=2, padding="same"),
            layers.BatchNormalization(),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),

            layers.Conv2D(512, 4, strides=2, padding="same"),
            layers.BatchNormalization(),
            layers.LeakyReLU(0.2),

            layers.Flatten(),
            layers.Dense(1),
        ],
        name="dcgan_discriminator",
    )
    return model


def denormalize(images):
    return np.clip((images + 1.0) / 2.0, 0.0, 1.0)


def save_image_grid(images, path, grid_size=5):
    images = denormalize(images)
    plt.figure(figsize=(grid_size, grid_size))
    for i in range(min(len(images), grid_size * grid_size)):
        plt.subplot(grid_size, grid_size, i + 1)
        plt.imshow(images[i])
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def diversity_score(images):
    images = denormalize(images).reshape(len(images), -1)
    pairs = []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            pairs.append(np.mean(np.abs(images[i] - images[j])))
    return float(np.mean(pairs)) if pairs else 0.0


def save_loss_plot(history_path, output_path):
    epochs, gen_losses, disc_losses, disc_accs = [], [], [], []
    with history_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            gen_losses.append(float(row["generator_loss"]))
            disc_losses.append(float(row["discriminator_loss"]))
            disc_accs.append(float(row["discriminator_accuracy"]))

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, gen_losses, label="Generator loss")
    plt.plot(epochs, disc_losses, label="Discriminator loss")
    plt.plot(epochs, disc_accs, label="Discriminator accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("DCGAN Training History")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main():
    args = parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = args.output_dir / "samples"
    sample_dir.mkdir(exist_ok=True)

    dataset, image_count = make_dataset(
        args.image_dir,
        args.image_size,
        args.batch_size,
        args.max_images,
    )

    generator = build_generator(args.noise_dim)
    discriminator = build_discriminator(args.image_size)

    bce = keras.losses.BinaryCrossentropy(from_logits=True)
    gen_optimizer = keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
    disc_optimizer = keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5)

    fixed_noise = tf.random.normal([args.sample_count, args.noise_dim])
    history_path = args.output_dir / "training_history.csv"

    @tf.function
    def train_step(real_images):
        batch_size = tf.shape(real_images)[0]
        noise = tf.random.normal([batch_size, args.noise_dim])

        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            fake_images = generator(noise, training=True)

            real_logits = discriminator(real_images, training=True)
            fake_logits = discriminator(fake_images, training=True)

            gen_loss = bce(tf.ones_like(fake_logits), fake_logits)
            real_loss = bce(tf.ones_like(real_logits), real_logits)
            fake_loss = bce(tf.zeros_like(fake_logits), fake_logits)
            disc_loss = real_loss + fake_loss

        gen_grads = gen_tape.gradient(gen_loss, generator.trainable_variables)
        disc_grads = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
        gen_optimizer.apply_gradients(zip(gen_grads, generator.trainable_variables))
        disc_optimizer.apply_gradients(zip(disc_grads, discriminator.trainable_variables))

        real_acc = tf.reduce_mean(tf.cast(real_logits > 0.0, tf.float32))
        fake_acc = tf.reduce_mean(tf.cast(fake_logits < 0.0, tf.float32))
        disc_acc = (real_acc + fake_acc) / 2.0
        return gen_loss, disc_loss, disc_acc

    with history_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "generator_loss", "discriminator_loss", "discriminator_accuracy"])

        print(f"Training DCGAN on {image_count} CelebA images from: {args.image_dir}")
        print(f"Saving results to: {args.output_dir}")

        for epoch in range(1, args.epochs + 1):
            gen_losses, disc_losses, disc_accs = [], [], []

            for real_batch in dataset:
                gen_loss, disc_loss, disc_acc = train_step(real_batch)
                gen_losses.append(float(gen_loss))
                disc_losses.append(float(disc_loss))
                disc_accs.append(float(disc_acc))

            avg_gen = float(np.mean(gen_losses))
            avg_disc = float(np.mean(disc_losses))
            avg_acc = float(np.mean(disc_accs))
            writer.writerow([epoch, avg_gen, avg_disc, avg_acc])
            f.flush()

            generated = generator(fixed_noise, training=False).numpy()
            save_image_grid(generated, sample_dir / f"epoch_{epoch:03d}.png")

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"G loss: {avg_gen:.4f} | D loss: {avg_disc:.4f} | D acc: {avg_acc:.4f}"
            )

    final_noise = tf.random.normal([args.sample_count, args.noise_dim])
    final_images = generator(final_noise, training=False).numpy()
    save_image_grid(final_images, args.output_dir / "final_generated_faces.png")
    save_loss_plot(history_path, args.output_dir / "training_loss_curve.png")

    div = diversity_score(final_images)
    with (args.output_dir / "analysis.txt").open("w") as f:
        f.write("Task 1: DCGAN Synthetic Face Generation Analysis\n")
        f.write(f"Dataset: CelebA aligned face images\n")
        f.write(f"Images used: {image_count}\n")
        f.write(f"Image size: {args.image_size}x{args.image_size}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Mean pairwise pixel L1 diversity score: {div:.6f}\n\n")
        f.write("Quality notes:\n")
        f.write("- Early epochs usually produce noisy blobs.\n")
        f.write("- Later epochs should form clearer face structure, eyes, hair, and skin tones.\n\n")
        f.write("Training challenges to discuss:\n")
        f.write("- Unstable convergence: generator and discriminator losses may oscillate.\n")
        f.write("- Mode collapse: generated faces may look too similar if diversity score is low.\n")
        f.write("- Poor image quality: blurry or distorted faces can happen with short training.\n")

    generator.save(args.output_dir / "dcgan_generator.keras")
    discriminator.save(args.output_dir / "dcgan_discriminator.keras")
    print(f"Final images saved: {args.output_dir / 'final_generated_faces.png'}")
    print(f"Analysis saved: {args.output_dir / 'analysis.txt'}")


if __name__ == "__main__":
    main()

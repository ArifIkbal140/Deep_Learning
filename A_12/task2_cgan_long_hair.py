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


DEFAULT_DATA_DIR = Path("archive (2)")
DEFAULT_IMAGE_DIR = DEFAULT_DATA_DIR / "img_align_celeba" / "img_align_celeba"
DEFAULT_ATTR_CSV = DEFAULT_DATA_DIR / "list_attr_celeba.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="Task 2: cGAN long-hair face generation on CelebA.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--attr-csv", type=Path, default=DEFAULT_ATTR_CSV)
    parser.add_argument("--dcgan-dir", type=Path, default=Path("task1_dcgan_results"))
    parser.add_argument("--output-dir", type=Path, default=Path("task2_cgan_results"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--noise-dim", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=30000)
    parser.add_argument("--sample-count", type=int, default=25)
    return parser.parse_args()


def attr_to_int(row, key):
    return int(row.get(key, -1))


def long_hair_label(row):
    if "Long_Hair" in row:
        return 1 if attr_to_int(row, "Long_Hair") == 1 else 0

    not_bald = attr_to_int(row, "Bald") == -1
    not_receding = attr_to_int(row, "Receding_Hairline") == -1
    no_hat = attr_to_int(row, "Wearing_Hat") == -1
    visible_style = (
        attr_to_int(row, "Wavy_Hair") == 1
        or attr_to_int(row, "Straight_Hair") == 1
        or attr_to_int(row, "Bangs") == 1
    )
    return 1 if (not_bald and not_receding and no_hat and visible_style) else 0


def load_metadata(attr_csv, image_dir, max_images):
    image_paths, labels = [], []
    positives = 0
    negatives = 0

    with attr_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_path = image_dir / row["image_id"]
            if not image_path.exists():
                continue

            label = long_hair_label(row)
            image_paths.append(str(image_path))
            labels.append(label)
            positives += int(label == 1)
            negatives += int(label == 0)

            if max_images and max_images > 0 and len(image_paths) >= max_images:
                break

    if not image_paths:
        raise FileNotFoundError("No matching CelebA images were found.")

    return image_paths, np.array(labels, dtype=np.int32), positives, negatives


def load_and_preprocess(path, label, image_size):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32)
    image = (image - 127.5) / 127.5
    return image, label


def make_dataset(image_paths, labels, image_size, batch_size):
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.shuffle(min(len(image_paths), 10000), reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda path, label: load_and_preprocess(path, label, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def build_generator(noise_dim):
    noise_input = layers.Input(shape=(noise_dim,), name="noise")
    label_input = layers.Input(shape=(), dtype="int32", name="long_hair_label")

    label_embedding = layers.Embedding(2, noise_dim)(label_input)
    label_embedding = layers.Flatten()(label_embedding)
    x = layers.Concatenate()([noise_input, label_embedding])

    x = layers.Dense(4 * 4 * 512, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Reshape((4, 4, 512))(x)

    for filters in [256, 128, 64]:
        x = layers.Conv2DTranspose(filters, 4, strides=2, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)

    output = layers.Conv2DTranspose(3, 4, strides=2, padding="same", activation="tanh")(x)
    return keras.Model([noise_input, label_input], output, name="cgan_generator")


def build_discriminator(image_size):
    image_input = layers.Input(shape=(image_size, image_size, 3), name="image")
    label_input = layers.Input(shape=(), dtype="int32", name="long_hair_label")

    label_embedding = layers.Embedding(2, image_size * image_size)(label_input)
    label_map = layers.Reshape((image_size, image_size, 1))(label_embedding)
    x = layers.Concatenate()([image_input, label_map])

    x = layers.Conv2D(64, 4, strides=2, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Dropout(0.3)(x)

    for filters in [128, 256, 512]:
        x = layers.Conv2D(filters, 4, strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)
        x = layers.Dropout(0.3)(x)

    x = layers.Flatten()(x)
    output = layers.Dense(1)(x)
    return keras.Model([image_input, label_input], output, name="cgan_discriminator")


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


def save_reference_grid(image_paths, labels, image_size, path, sample_count):
    positive_paths = [p for p, label in zip(image_paths, labels) if int(label) == 1][:sample_count]
    images = []
    for image_path in positive_paths:
        image = load_and_preprocess(tf.constant(image_path), tf.constant(1, dtype=tf.int32), image_size)[0]
        images.append(image.numpy())
    if images:
        grid_size = int(np.ceil(np.sqrt(len(images))))
        save_image_grid(np.array(images), path, grid_size=grid_size)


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
    plt.title("cGAN Long-Hair Training History")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def dcgan_final_metrics(dcgan_dir):
    history_path = dcgan_dir / "training_history.csv"
    if not history_path.exists():
        return None

    last_row = None
    with history_path.open(newline="") as f:
        for row in csv.DictReader(f):
            last_row = row
    return last_row


def main():
    args = parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = args.output_dir / "samples_long_hair"
    sample_dir.mkdir(exist_ok=True)

    image_paths, labels, positives, negatives = load_metadata(args.attr_csv, args.image_dir, args.max_images)
    dataset = make_dataset(image_paths, labels, args.image_size, args.batch_size)
    save_reference_grid(
        image_paths,
        labels,
        args.image_size,
        args.output_dir / "real_long_hair_reference.png",
        args.sample_count,
    )

    generator = build_generator(args.noise_dim)
    discriminator = build_discriminator(args.image_size)

    bce = keras.losses.BinaryCrossentropy(from_logits=True)
    gen_optimizer = keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
    disc_optimizer = keras.optimizers.Adam(learning_rate=0.0002, beta_1=0.5)

    fixed_noise = tf.random.normal([args.sample_count, args.noise_dim])
    fixed_long_hair_labels = tf.ones([args.sample_count], dtype=tf.int32)
    history_path = args.output_dir / "training_history.csv"

    @tf.function
    def train_step(real_images, real_labels):
        batch_size = tf.shape(real_images)[0]
        noise = tf.random.normal([batch_size, args.noise_dim])
        fake_labels = tf.random.uniform([batch_size], minval=0, maxval=2, dtype=tf.int32)

        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            fake_images = generator([noise, fake_labels], training=True)

            real_logits = discriminator([real_images, real_labels], training=True)
            fake_logits = discriminator([fake_images, fake_labels], training=True)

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

        print(f"Training cGAN on {len(image_paths)} CelebA images from: {args.image_dir}")
        print(f"Long-hair positive labels: {positives} | negative labels: {negatives}")
        print(f"Saving results to: {args.output_dir}")

        for epoch in range(1, args.epochs + 1):
            gen_losses, disc_losses, disc_accs = [], [], []

            for real_batch, label_batch in dataset:
                gen_loss, disc_loss, disc_acc = train_step(real_batch, label_batch)
                gen_losses.append(float(gen_loss))
                disc_losses.append(float(disc_loss))
                disc_accs.append(float(disc_acc))

            avg_gen = float(np.mean(gen_losses))
            avg_disc = float(np.mean(disc_losses))
            avg_acc = float(np.mean(disc_accs))
            writer.writerow([epoch, avg_gen, avg_disc, avg_acc])
            f.flush()

            generated = generator([fixed_noise, fixed_long_hair_labels], training=False).numpy()
            save_image_grid(generated, sample_dir / f"epoch_{epoch:03d}_long_hair.png")

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"G loss: {avg_gen:.4f} | D loss: {avg_disc:.4f} | D acc: {avg_acc:.4f}"
            )

    final_noise = tf.random.normal([args.sample_count, args.noise_dim])
    final_labels = tf.ones([args.sample_count], dtype=tf.int32)
    final_images = generator([final_noise, final_labels], training=False).numpy()
    save_image_grid(final_images, args.output_dir / "final_long_hair_generated_faces.png")
    save_loss_plot(history_path, args.output_dir / "training_loss_curve.png")

    div = diversity_score(final_images)
    dcgan_metrics = dcgan_final_metrics(args.dcgan_dir)

    with (args.output_dir / "comparison_with_dcgan.txt").open("w") as f:
        f.write("Task 2: Conditional GAN Long-Hair Face Generation Analysis\n\n")
        f.write("Dataset and condition:\n")
        f.write("- Dataset: CelebA aligned face images\n")
        f.write("- Conditioning attribute: long hair\n")
        f.write("- Exact Long_Hair column was not present in this CelebA CSV.\n")
        f.write("- A proxy long-hair label was built from hair-related attributes: not Bald, not Receding_Hairline, not Wearing_Hat, and Wavy_Hair/Straight_Hair/Bangs.\n")
        f.write(f"- Images used: {len(image_paths)}\n")
        f.write(f"- Positive long-hair proxy labels: {positives}\n")
        f.write(f"- Negative labels: {negatives}\n")
        f.write(f"- Epochs trained: {args.epochs}\n")
        f.write(f"- Batch size: {args.batch_size}\n")
        f.write(f"- Mean pairwise pixel L1 diversity score: {div:.6f}\n\n")

        f.write("Generated image quality:\n")
        f.write("- The cGAN generated samples using label=1, meaning the generator was asked for long-hair-style faces.\n")
        f.write("- Outputs should be compared with real_long_hair_reference.png and final_long_hair_generated_faces.png.\n")
        f.write("- Because the label is a proxy, hair length is not perfectly supervised, but visible hair structure should be encouraged.\n\n")

        f.write("Comparison with Task 1 DCGAN:\n")
        if dcgan_metrics:
            f.write(f"- DCGAN final generator loss: {float(dcgan_metrics['generator_loss']):.4f}\n")
            f.write(f"- DCGAN final discriminator loss: {float(dcgan_metrics['discriminator_loss']):.4f}\n")
            f.write(f"- DCGAN final discriminator accuracy: {float(dcgan_metrics['discriminator_accuracy']):.4f}\n")
        else:
            f.write("- DCGAN training history was not found, so numerical comparison is unavailable.\n")
        f.write("- DCGAN learns an unconditional face distribution, so generated faces may mix short hair, long hair, male, female, and many other attributes randomly.\n")
        f.write("- cGAN receives explicit label information, so generation can be guided toward the requested condition.\n")
        f.write("- Conditioning improves controllability, but it can reduce diversity if the model overuses a narrow visual pattern for the condition.\n\n")

        f.write("Observed challenges:\n")
        f.write("- GAN losses oscillate, so convergence is not smooth.\n")
        f.write("- The discriminator may remain stronger than the generator.\n")
        f.write("- Proxy labels introduce noise because CelebA does not provide an exact Long_Hair column here.\n")
        f.write("- Generated images can remain blurry or show artifacts around hair boundaries.\n")

    generator.save(args.output_dir / "cgan_long_hair_generator.keras")
    discriminator.save(args.output_dir / "cgan_long_hair_discriminator.keras")
    print(f"Final long-hair images saved: {args.output_dir / 'final_long_hair_generated_faces.png'}")
    print(f"Comparison saved: {args.output_dir / 'comparison_with_dcgan.txt'}")


if __name__ == "__main__":
    main()

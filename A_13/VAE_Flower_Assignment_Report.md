# Variational Autoencoder on Flower Image Dataset

## 1. Introduction

This assignment implements a Variational Autoencoder (VAE) for flower image reconstruction and image generation. A VAE is a deep generative model that learns a compact probabilistic latent representation of input data. Unlike a normal autoencoder, it does not encode an image into only one fixed vector. Instead, it learns the mean and variance of a latent distribution, then samples from that distribution to reconstruct or generate images.

The main objectives of this experiment were:

- To train a convolutional VAE on a custom flower image dataset.
- To reconstruct flower images from the validation set.
- To generate new flower-like images from randomly sampled latent vectors.
- To compare Binary Cross Entropy (BCE) and Mean Squared Error (MSE) as reconstruction losses.
- To observe the effect of KL divergence in regularizing the latent space.

## 2. Dataset Collection and Description

The dataset used in this experiment is a flower image dataset stored in `A_13/flower`. It contains five flower categories:

| Class | Number of Images |
|---|---:|
| lily | 5 |
| rose | 5 |
| sunflower | 5 |
| waterlily | 5 |
| whiterose | 5 |
| **Total** | **25** |

The images are stored in class-wise folders. The dataset contains `.jpeg`, `.jpg`, and `.webp` images. Although the folders are class-labeled, the VAE was trained in an unsupervised way. The model did not use class labels during training; it only learned from the visual structure of the images.

Because the dataset is small, the model's generated images are expected to be limited in diversity and quality. However, the dataset is sufficient for practicing VAE reconstruction, latent sampling, and BCE vs MSE comparison.

## 3. Data Preprocessing

The preprocessing pipeline was designed to make all images suitable for CNN-based VAE training.

The steps were:

- All images were loaded using PIL.
- Images were converted to RGB format.
- Images were resized to `64 x 64` pixels.
- Pixel values were converted to tensors and normalized to the range `[0, 1]`.
- The dataset was split into training and validation sets using an 80:20 split.

For 25 total images:

- Training images: 20
- Validation images: 5

The batch size was set to 16. Since the dataset was small, each epoch contained only a few batches.

## 4. Variational Autoencoder Architecture

The VAE architecture consisted of two main parts: an encoder and a decoder.

### Encoder

The encoder compressed each input image into a latent representation. It used a sequence of convolutional layers:

- Conv2D: 3 -> 32 channels, image size 64 -> 32
- Conv2D: 32 -> 64 channels, image size 32 -> 16
- Conv2D: 64 -> 128 channels, image size 16 -> 8
- Conv2D: 128 -> 256 channels, image size 8 -> 4

Each convolution block used Batch Normalization and ReLU activation.

After flattening, two fully connected layers produced:

- `mu`: mean of the latent distribution
- `logvar`: logarithm of variance of the latent distribution

### Latent Space

The latent dimension was set to 64. The model used the reparameterization trick:

```text
std = exp(0.5 * logvar)
eps ~ N(0, I)
z = mu + eps * std
```

This allows backpropagation through the sampling process.

### Decoder

The decoder reconstructed the image from the latent vector. It used a fully connected layer followed by transposed convolution layers:

- Latent vector -> 256 x 4 x 4 feature map
- ConvTranspose2D: 256 -> 128, image size 4 -> 8
- ConvTranspose2D: 128 -> 64, image size 8 -> 16
- ConvTranspose2D: 64 -> 32, image size 16 -> 32
- ConvTranspose2D: 32 -> 3, image size 32 -> 64

The final activation was Sigmoid, so the output pixel values stayed in `[0, 1]`.

## 5. Experimental Setup

The experiment was run locally using Python, PyTorch, torchvision, pandas, matplotlib, PIL, and tqdm.

Main configuration:

| Parameter | Value |
|---|---:|
| Image size | 64 x 64 |
| Channels | 3 |
| Batch size | 16 |
| Latent dimension | 64 |
| Epochs | 40 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| KL weight | 1.0 |
| Device | CPU |

Two VAE models were trained:

- VAE with BCE reconstruction loss
- VAE with MSE reconstruction loss

Both models used the same architecture, same dataset split, and same training settings. The only difference was the reconstruction loss function.

## 6. Results and Discussion

### Reconstruction Results

The reconstruction results compare original validation images with reconstructed outputs. The top row contains original images, and the bottom row contains reconstructed images.

**BCE Reconstruction**

![BCE Reconstruction](vae_flower_results/reconstruction_bce.png)

**MSE Reconstruction**

![MSE Reconstruction](vae_flower_results/reconstruction_mse.png)

The VAE was able to learn the general color and shape patterns of the flower images. However, because the dataset contained only 25 images, the reconstructions were not highly detailed. The reconstructed images appeared smoother than the original images, which is common in VAE models because the latent space is regularized by the KL divergence term.

### Generated Images from Sampled Latent Vectors

After training, five random latent vectors were sampled from a standard normal distribution:

```text
z ~ N(0, I)
```

The decoder then generated images from these sampled latent vectors.

**BCE Generated Images**

![BCE Generated Images](vae_flower_results/generated_5_images_bce.png)

**MSE Generated Images**

![MSE Generated Images](vae_flower_results/generated_5_images_mse.png)

The generated images show that the decoder learned some flower-like color distributions and visual patterns. However, the generated samples were limited because the dataset was very small. A larger dataset would help the VAE learn a richer latent space and generate more realistic images.

### Comparison of BCE and MSE Reconstruction Losses

Training curves for total loss were generated for both BCE and MSE models.

**BCE Training Curve**

![BCE Training Curve](vae_flower_results/training_curve_bce.png)

**MSE Training Curve**

![MSE Training Curve](vae_flower_results/training_curve_mse.png)

Separate reconstruction loss and KL divergence graphs were also generated.

**BCE Reconstruction Loss**

![BCE Reconstruction Loss](vae_flower_results/reconstruction_loss_curve_bce.png)

**BCE KL Divergence Loss**

![BCE KL Loss](vae_flower_results/kl_loss_curve_bce.png)

**MSE Reconstruction Loss**

![MSE Reconstruction Loss](vae_flower_results/reconstruction_loss_curve_mse.png)

**MSE KL Divergence Loss**

![MSE KL Loss](vae_flower_results/kl_loss_curve_mse.png)

The final evaluation values were:

| Loss Type | Average MSE | Average MAE | Original Sharpness | Reconstructed Sharpness | Generated Diversity |
|---|---:|---:|---:|---:|---:|
| BCE | 0.04135 | 0.15782 | 0.11226 | 0.06758 | 0.00603 |
| MSE | 0.04024 | 0.15821 | 0.11226 | 0.06114 | 0.01059 |

Discussion:

- MSE achieved a slightly lower average MSE than BCE.
- BCE achieved a slightly lower average MAE than MSE.
- BCE reconstructions had a slightly higher sharpness score than MSE reconstructions.
- MSE generated images had a higher diversity score than BCE generated images.
- Overall, the difference between BCE and MSE was small because the dataset was very limited.

For this dataset, MSE performed slightly better in terms of average MSE and generated image diversity, while BCE produced slightly sharper reconstructions according to the sharpness metric.

## 7. Mathematical Derivation of KL Divergence

In a Variational Autoencoder, the encoder approximates the posterior distribution:

```text
q(z|x) = N(mu, sigma^2)
```

The prior distribution is usually chosen as:

```text
p(z) = N(0, I)
```

The KL divergence measures how different the learned latent distribution `q(z|x)` is from the prior distribution `p(z)`.

For a Gaussian latent variable:

```text
KL(q(z|x) || p(z)) = 0.5 * sum(mu^2 + sigma^2 - log(sigma^2) - 1)
```

In implementation:

```text
logvar = log(sigma^2)
sigma^2 = exp(logvar)
```

Therefore:

```text
KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
```

The complete VAE loss is:

```text
VAE Loss = Reconstruction Loss + KL Divergence
```

The reconstruction loss forces the output image to look like the input image. The KL divergence forces the latent distribution to stay close to a standard normal distribution. This makes the latent space smooth and continuous, which helps the decoder generate meaningful images from random latent vectors.

## 8. Challenges Encountered and Solutions

| Challenge | Solution |
|---|---|
| The original notebook was written for Google Colab paths such as `/content/...`. | The dataset path was changed to the local flower dataset folder `flower`, and the result path was changed to `vae_flower_results`. |
| The flower dataset was very small, with only 25 images. | The model was still trained for practice, but the results were discussed with the limitation clearly mentioned. |
| Notebook output was not initially visible inside `a.ipynb`. | The notebook was executed and saved with embedded outputs so that code and results appear in the same file. |
| BCE and MSE total loss graphs were available, but reconstruction and KL losses were not shown separately. | Separate graphs were added for reconstruction loss and KL divergence for both BCE and MSE models. |
| Local Windows/OneDrive permission issues occurred while saving the notebook. | The notebook was saved with elevated write permission after execution. |
| VAE reconstructions appeared smooth and less detailed. | This was explained as a common VAE behavior caused by latent regularization and limited training data. |

## 9. Conclusion

This assignment successfully implemented a convolutional Variational Autoencoder on a flower image dataset. The VAE learned to compress flower images into a 64-dimensional latent space and reconstruct them using a decoder. It also generated new flower-like images from randomly sampled latent vectors.

The experiment compared BCE and MSE reconstruction losses. MSE achieved a slightly lower average MSE and higher generated image diversity, while BCE produced slightly sharper reconstructions. However, because the dataset was very small, the performance difference was limited.

The KL divergence term played an important role in regularizing the latent space. It helped the model learn a smoother distribution, which is necessary for generating images from random latent samples. Overall, the experiment demonstrated the basic working process of VAE-based image reconstruction and generation.

## 10. References

1. Kingma, D. P., and Welling, M. "Auto-Encoding Variational Bayes." International Conference on Learning Representations, 2014.
2. Goodfellow, I., Bengio, Y., and Courville, A. *Deep Learning*. MIT Press, 2016.
3. PyTorch Documentation. "torch.nn" and "torch.optim" modules.
4. torchvision Documentation. "transforms" and "utils" modules.
5. Project notebook: `A_13/a.ipynb`.
6. Project result folder: `A_13/vae_flower_results`.

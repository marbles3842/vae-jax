# Bernoulli VAE with Flax NNX

This project is a clean, minimal implementation of a Bernoulli Variational Autoencoder (VAE) using JAX and the Flax NNX API. It trains a VAE on the MNIST dataset using ancestral sampling to generate new binary digits.

## Project Structure

*   `vae_jax/models/vae.py`: Defines the VAE model components (prior, encoder, decoder, and ELBO calculation) as Flax NNX modules using Distrax for probability distributions.
*   `vae_jax/data/mnist.py`: Uses Google's Grain and Hugging Face Datasets to load, binarize, and batch the MNIST dataset.
*   `main.py`: The central execution entry point which parses arguments, manages model saving/loading, and runs the training or sampling pipeline.
*   `train.py`: Contains training loop logic, including `train_step`, and updates an interactive progress bar using `tqdm`.
*   `sample.py`: Contains VAE sample generation logic and grid image saving function (`save_samples`).
*   `requirements.txt`: Specifies the core Python package requirements.

## Dependencies

The implementation relies on the following key dependencies:
*   **JAX / Jaxlib**: Core high-performance numerical computing library.
*   **Flax (NNX)**: Neural network library for JAX (utilizing NNX's module system).
*   **Distrax**: Probability distributions library for JAX.
*   **Optax**: Gradient processing and optimization library.
*   **Grain**: Library for fast data loading and preprocessing.
*   **Hugging Face Datasets**: Used for fetching the raw MNIST dataset.
*   **Matplotlib & NumPy**: For data manipulation and saving generated samples.
*   **tqdm**: For displaying the interactive progress bar.

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
To train the VAE on MNIST:
```bash
python main.py train --epochs 20 --batch-size 128 --model model.msgpack
```
This trains the model for 20 epochs and saves the model parameters to `models/model.msgpack`.

### 3. Generate samples
To load the trained model parameters and generate digit samples:
```bash
python main.py sample --model model.msgpack --samples samples.png --n-samples 64
```
This loads parameters from `models/model.msgpack` and generates `samples/samples.png` using the decoder's expected pixel probabilities in `[0, 1]`.

## Supported Priors

This repository supports three different latent prior distributions:
1. **Standard Gaussian (`GaussianPrior`)**: A standard normal distribution ($\mathcal{N}(0, I)$) where the mean is fixed to 0 and variance is fixed to 1.
2. **Mixture of Gaussians (MoG) (`MixtureOfGaussians`)**: A multimodal prior represented as a mixture of multiple diagonal-covariance Gaussian distributions, where the mixture weights, means, and standard deviations are learnable parameters.
3. **VampPrior (`VampPrior`)**: A Variational Mixture of Posteriors prior, which utilizes learnable pseudo-inputs passed through the variational encoder to construct the mixture components. This aligns the prior distribution closely with the variational posterior.

## Samples

Generated MNIST digit samples (64 samples per prior, trained with `--epochs 20 --batch-size 128`):

| Gaussian (`gauss`) | Mixture of Gaussians (`mog`) | VampPrior (`vamp`) |
| :---: | :---: | :---: |
| ![Gaussian Prior Samples](samples/samples_gauss.png) | ![Mixture of Gaussians Prior Samples](samples/samples_mog.png) | ![VampPrior Samples](samples/samples_vamp.png) |

## References and Inspiration

If you use or build upon this codebase, please cite:
* **Book Citation:**
  J. M. Tomczak. *Deep Generative Modeling*. Springer, 2024. URL: [https://link.springer.com/book/10.1007/978-3-031-64087-2](https://link.springer.com/book/10.1007/978-3-031-64087-2).
* **Inspiration:**
  This code implementation was inspired by Jes Frellsen's implementation for course 02460 (Advanced Machine Learning Spring) at the Technical University of Denmark (DTU).

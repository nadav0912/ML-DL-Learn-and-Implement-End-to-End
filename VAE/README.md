# Variational Autoencoder (VAE) on MNIST

<img width="1190" height="369" alt="output" src="https://github.com/user-attachments/assets/ce193d00-6ace-4158-91be-b40872a424ab" />

A simple PyTorch implementation of a Variational Autoencoder (VAE) trained on the MNIST dataset. Although this is a minimal implementation built primarily for learning and intuition, it serves its purpose well, it is really cool to see how a model with just two linear layers in the encoder and two linear layers in the decoder is enough to get good results on a simple dataset like MNIST.

> **Prerequisite:** Before diving into VAEs, it is important to understand how a standard **Autoencoder** (encoder-decoder architecture) works.

## Folder Contents

* **`model.py`** – Defines the VAE architecture (encoder, reparameterization trick, and decoder).
* **`train.ipynb`** – Jupyter notebook for training the model, tracking the loss, and visualizing results (reconstructions, randomly generated digits, and latent space interpolation).
* **`VAE_Study_Notes.pdf`** – Personal notes written while studying the topic, explaining the concepts in my own words as a quick reference for the future.

## Learning Resources & Implementation Notes

* **Theory:** Learned from the lecture [MIT 6.S191: Deep Generative Modeling](https://www.youtube.com/watch?v=R8V8CbuxryI&t=13s). It gives a great high-level overview, though it doesn't go deep enough into every detail, so I also used an AI chat model along the way to fill in the gaps and clarify the math.
* **Initial Implementation:** Based on [this PyTorch VAE tutorial](https://www.youtube.com/watch?v=VELQT1-hILo). I found and fixed several bugs from the original video code (such as the KL Divergence calculation, missing activation functions, and numerical stability) and added improvements and visualizations beyond what was shown.

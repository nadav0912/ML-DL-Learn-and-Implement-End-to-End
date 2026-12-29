import torch
from torch import nn
from torch.nn import functional as F

class VAE(nn.Module):
    def __init__(self, input_dim=784, h_dim=200, z_dim=20):
        super().__init__()

        # Encoder
        self.img_2hid = nn.Linear(input_dim, h_dim)
        self.hid_2mu = nn.Linear(h_dim, z_dim) # mean vector
        self.hid_2sigma = nn.Linear(h_dim, z_dim) # standard deviation vector

        # Decoder
        self.z_2hid = nn.Linear(z_dim, h_dim)
        self.hid_2img = nn.Linear(h_dim, input_dim)

        self.relu = nn.ReLU()

    def encode(self, x):
        h = self.relu(self.img_2hid(x))
        mu, sigma = self.hid_2mu(h), self.hid_2sigma(h) 
        
        return mu, sigma

    def decode(self, z):
        h = self.relu(self.z_2hid(z))
        img = self.hid_2img(h)
        
        return torch.sigmoid(img) # image pixel values are between 0 and 1
    
    def forward(self, x):
        mu, sigma = self.encode(x)
        epsilon = torch.randn_like(sigma) # random noise from standard normal distribution
        z_reparamtrized = mu + sigma * epsilon
        x_reconstructed = self.decode(z_reparamtrized)

        return x_reconstructed, mu, sigma

if __name__ == "__main__":
    x = torch.randn(1, 784) # 28x28=784
    vae = VAE()
    x_reconstructed, mu, sigma = vae(x)
    print(x_reconstructed.shape)
    print(mu.shape)
    print(sigma.shape)

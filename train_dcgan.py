import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

from app.generator import DCGANGenerator


class DCGANDiscriminator(nn.Module):
	def __init__(self, image_channels: int = 3, feature_maps: int = 64):
		super().__init__()
		self.net = nn.Sequential(
			nn.Conv2d(image_channels, feature_maps, 4, 2, 1, bias=False),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(feature_maps, feature_maps * 2, 4, 2, 1, bias=False),
			nn.BatchNorm2d(feature_maps * 2),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(feature_maps * 2, feature_maps * 4, 4, 2, 1, bias=False),
			nn.BatchNorm2d(feature_maps * 4),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(feature_maps * 4, feature_maps * 8, 4, 2, 1, bias=False),
			nn.BatchNorm2d(feature_maps * 8),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(feature_maps * 8, 1, 4, 1, 0, bias=False),
			nn.Sigmoid(),
		)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x).view(-1)


def train(args):
	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
	transform = transforms.Compose([
		transforms.Resize(64),
		transforms.CenterCrop(64),
		transforms.ToTensor(),
		transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
	])
	dataset = datasets.ImageFolder(root=args.data, transform=transform)
	loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=False)

	G = DCGANGenerator(latent_dim=args.latent, image_channels=3, feature_maps=64).to(device)
	D = DCGANDiscriminator(image_channels=3, feature_maps=64).to(device)

	criterion = nn.BCELoss()
	optimizerD = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
	optimizerG = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))

	real_label = 1.0
	fake_label = 0.0

	os.makedirs(args.out, exist_ok=True)

	for epoch in range(args.epochs):
		for i, (imgs, _) in enumerate(loader):
			imgs = imgs.to(device)
			b_size = imgs.size(0)

			# Train D with real
			D.zero_grad(set_to_none=True)
			labels = torch.full((b_size,), real_label, dtype=torch.float, device=device)
			output = D(imgs)
			lossD_real = criterion(output, labels)
			lossD_real.backward()

			# Train D with fake
			noise = torch.randn(b_size, args.latent, 1, 1, device=device)
			fake = G(noise)
			labels.fill_(fake_label)
			output_fake = D(fake.detach())
			lossD_fake = criterion(output_fake, labels)
			lossD_fake.backward()
			optimizerD.step()

			# Train G
			G.zero_grad(set_to_none=True)
			labels.fill_(real_label)
			output_fake2 = D(fake)
			lossG = criterion(output_fake2, labels)
			lossG.backward()
			optimizerG.step()

			if i % 100 == 0:
				utils.save_image(fake[:64], os.path.join(args.out, f"samples_e{epoch}_i{i}.png"), nrow=8, normalize=True, value_range=(-1, 1))

		print(f"Epoch {epoch+1}/{args.epochs} done")
		# Robust save on Windows: write to temp then replace
		final_path = os.path.join(args.out, 'generator.pth')
		tmp_path = os.path.join(args.out, 'generator.tmp.pth')
		try:
			torch.save(G.state_dict(), tmp_path)
			os.replace(tmp_path, final_path)
		except Exception:
			# Fallback: save per-epoch checkpoint
			fallback = os.path.join(args.out, f'generator_epoch{epoch+1}.pth')
			torch.save(G.state_dict(), fallback)

	print('Training complete. Generator saved.')


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--data', required=True, help='Path to training data root, e.g., dataset64/train')
	parser.add_argument('--out', default='models', help='Output directory for models and samples')
	parser.add_argument('--epochs', type=int, default=20)
	parser.add_argument('--batch', type=int, default=128)
	parser.add_argument('--latent', type=int, default=100)
	parser.add_argument('--lr', type=float, default=0.0002)
	args = parser.parse_args()
	train(args)


if __name__ == '__main__':
	main()

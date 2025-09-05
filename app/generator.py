from __future__ import annotations

from typing import List, Optional

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn as nn


class DCGANGenerator(nn.Module):
	def __init__(self, latent_dim: int = 100, image_channels: int = 3, feature_maps: int = 64):
		super().__init__()
		self.latent_dim = latent_dim
		self.net = nn.Sequential(
			# input Z goes into a convolution
			nn.ConvTranspose2d(latent_dim, feature_maps * 8, 4, 1, 0, bias=False),
			nn.BatchNorm2d(feature_maps * 8),
			nn.ReLU(True),
			# state size: (feature_maps*8) x 4 x 4
			nn.ConvTranspose2d(feature_maps * 8, feature_maps * 4, 4, 2, 1, bias=False),
			nn.BatchNorm2d(feature_maps * 4),
			nn.ReLU(True),
			# state size: (feature_maps*4) x 8 x 8
			nn.ConvTranspose2d(feature_maps * 4, feature_maps * 2, 4, 2, 1, bias=False),
			nn.BatchNorm2d(feature_maps * 2),
			nn.ReLU(True),
			# state size: (feature_maps*2) x 16 x 16
			nn.ConvTranspose2d(feature_maps * 2, feature_maps, 4, 2, 1, bias=False),
			nn.BatchNorm2d(feature_maps),
			nn.ReLU(True),
			# state size: (feature_maps) x 32 x 32
			nn.ConvTranspose2d(feature_maps, image_channels, 4, 2, 1, bias=False),
			nn.Tanh()
			# output: image_channels x 64 x 64
		)

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		return self.net(z)


def build_dcgan_generator(latent_dim: int = 100, image_channels: int = 3, feature_maps: int = 64) -> DCGANGenerator:
	gen = DCGANGenerator(latent_dim=latent_dim, image_channels=image_channels, feature_maps=feature_maps)
	return gen


def _postprocess_tensor(img_tensor: torch.Tensor) -> Image.Image:
	# input expected in [-1, 1]; convert to PIL Image 64x64
	img_tensor = (img_tensor.clamp(-1, 1) + 1) / 2.0  # [0,1]
	# light smoothing in tensor space
	img_tensor = torch.nn.functional.avg_pool2d(img_tensor, kernel_size=2, stride=1, padding=1)
	img_tensor = img_tensor.mul(255).byte().cpu().numpy()
	img = np.transpose(img_tensor, (1, 2, 0))  # HWC
	return Image.fromarray(img)


def _target_hue_for_color(color: str) -> Optional[int]:
	color = color.lower().strip()
	mapping = {
		"red": 0,
		"yellow": 60,
		"green": 120,
		"blue": 240,
	}
	return mapping.get(color)


def shift_hue_towards(image: Image.Image, color_hint: Optional[str], strength: float = 0.6) -> Image.Image:
	if not color_hint:
		return image
	h = _target_hue_for_color(color_hint)
	if h is None:
		return image
	img = image.convert('HSV')
	h_np = np.array(img)
	target = (np.ones_like(h_np[..., 0]) * h).astype(np.uint8)
	h_np[..., 0] = ((1 - strength) * h_np[..., 0] + strength * target).astype(np.uint8)
	return Image.fromarray(h_np, mode='HSV').convert('RGB')


def enforce_rotational_symmetry(image: Image.Image, folds: int = 4) -> Image.Image:
	imgs = []
	for k in range(folds):
		imgs.append(image.rotate(360.0 * k / folds, resample=Image.BILINEAR))
	arr = np.mean([np.array(im, dtype=np.float32) for im in imgs], axis=0)
	arr = np.clip(arr, 0, 255).astype(np.uint8)
	return Image.fromarray(arr)


def upscale_and_denoise(image: Image.Image, out_size: int = 256, denoise: bool = True) -> Image.Image:
	# High-quality upscale
	img = image.resize((out_size, out_size), resample=Image.LANCZOS)
	if denoise:
		# Gentle blur followed by unsharp mask to keep edges crisp
		img = img.filter(ImageFilter.GaussianBlur(radius=0.7))
		img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=3))
		# Median filter to remove salt-and-pepper noise
		img = img.filter(ImageFilter.MedianFilter(size=3))
	return img


def enhance_patterns(image: Image.Image) -> Image.Image:
	"""Enhance rangoli patterns for better visibility"""
	# Convert to numpy for processing
	img_array = np.array(image, dtype=np.float32) / 255.0
	
	# Apply very gentle edge enhancement to avoid overexposure
	from scipy import ndimage
	# Sobel edge detection
	sobel_x = ndimage.sobel(img_array, axis=1)
	sobel_y = ndimage.sobel(img_array, axis=2)
	edges = np.sqrt(sobel_x**2 + sobel_y**2)
	
	# Very gentle edge enhancement to prevent overexposure
	enhanced = img_array + 0.05 * edges
	
	# Apply gentle contrast enhancement
	enhanced = np.clip(enhanced, 0, 1)
	
	# Convert back to PIL
	enhanced = (enhanced * 255).astype(np.uint8)
	return Image.fromarray(enhanced)


def sharpen_patterns(image: Image.Image) -> Image.Image:
	"""Apply pattern-specific sharpening"""
	# Gentle unsharp mask to prevent overexposure
	img = image.filter(ImageFilter.UnsharpMask(radius=1.0, percent=110, threshold=5))
	# Gentle edge enhancement
	img = img.filter(ImageFilter.EDGE_ENHANCE)
	return img


def adjust_contrast(image: Image.Image, factor: float = 1.2) -> Image.Image:
	"""Adjust contrast to prevent overexposure"""
	from PIL import ImageEnhance
	enhancer = ImageEnhance.Contrast(image)
	return enhancer.enhance(factor)


def adjust_brightness(image: Image.Image, factor: float = 0.9) -> Image.Image:
	"""Reduce brightness to prevent overexposure"""
	from PIL import ImageEnhance
	enhancer = ImageEnhance.Brightness(image)
	return enhancer.enhance(factor)


def create_circular_rangoli(patterns: List[Image.Image], size: int = 512) -> Image.Image:
	"""Arrange multiple rangoli patterns in a circular formation"""
	import math
	
	# Create a transparent background
	canvas = Image.new('RGBA', (size, size), (0, 0, 0, 0))
	
	# Calculate positions for circular arrangement
	center_x, center_y = size // 2, size // 2
	radius = size // 4  # Smaller radius to bring patterns closer
	
	# Make patterns larger and closer together
	pattern_size = size // 4  # Much larger patterns
	
	for i, pattern in enumerate(patterns[:6]):  # Use 6 patterns for better spacing
		# Calculate angle for this pattern
		angle = (i * 360 / 6) * math.pi / 180
		
		# Calculate position
		x = center_x + radius * math.cos(angle) - pattern_size // 2
		y = center_y + radius * math.sin(angle) - pattern_size // 2
		
		# Resize and paste pattern
		resized_pattern = pattern.resize((pattern_size, pattern_size), Image.LANCZOS)
		canvas.paste(resized_pattern, (int(x), int(y)))
	
	# Add a center pattern (larger)
	if len(patterns) > 0:
		center_pattern_size = size // 3
		center_pattern = patterns[0].resize((center_pattern_size, center_pattern_size), Image.LANCZOS)
		center_x_pos = center_x - center_pattern_size // 2
		center_y_pos = center_y - center_pattern_size // 2
		canvas.paste(center_pattern, (center_x_pos, center_y_pos))
	
	return canvas.convert('RGB')


def create_semicircular_rangoli(patterns: List[Image.Image], size: int = 512) -> Image.Image:
	"""Arrange multiple rangoli patterns in a semicircular formation"""
	import math
	
	# Create a transparent background
	canvas = Image.new('RGBA', (size, size), (0, 0, 0, 0))
	
	# Calculate positions for semicircular arrangement
	center_x, center_y = size // 2, size // 2
	radius = size // 4  # Smaller radius for closer patterns
	
	# Make patterns larger
	pattern_size = size // 4  # Much larger patterns
	
	for i, pattern in enumerate(patterns[:5]):  # Use 5 patterns for better spacing
		# Calculate angle for semicircle (0 to 180 degrees)
		angle = (i * 180 / 4) * math.pi / 180  # 4 positions for 5 patterns
		
		# Calculate position
		x = center_x + radius * math.cos(angle) - pattern_size // 2
		y = center_y + radius * math.sin(angle) - pattern_size // 2
		
		# Resize and paste pattern
		resized_pattern = pattern.resize((pattern_size, pattern_size), Image.LANCZOS)
		canvas.paste(resized_pattern, (int(x), int(y)))
	
	# Add a center pattern at the bottom
	if len(patterns) > 0:
		center_pattern_size = size // 3
		center_pattern = patterns[0].resize((center_pattern_size, center_pattern_size), Image.LANCZOS)
		center_x_pos = center_x - center_pattern_size // 2
		center_y_pos = center_y + size // 6  # Position below center
		canvas.paste(center_pattern, (center_x_pos, center_y_pos))
	
	return canvas.convert('RGB')


def create_square_rangoli(patterns: List[Image.Image], size: int = 512) -> Image.Image:
	"""Create a clean square rangoli with distinct, visible patterns"""
	# Create a light gray background for better pattern visibility
	canvas = Image.new('RGB', (size, size), (240, 240, 240))
	
	# Create a simple 2x2 grid with clear separation
	pattern_size = (size - 60) // 2  # Leave more space for borders
	margin = 30  # Larger margin around the canvas
	
	# Use 4 patterns in a 2x2 grid with clear separation
	for i, pattern in enumerate(patterns[:4]):
		row = i // 2
		col = i % 2
		
		# Calculate position with clear separation
		x = margin + col * (pattern_size + 30)  # 30px gap between patterns
		y = margin + row * (pattern_size + 30)  # 30px gap between patterns
		
		# Resize pattern
		resized_pattern = pattern.resize((pattern_size, pattern_size), Image.LANCZOS)
		
		# Paste directly without blending for clear visibility
		canvas.paste(resized_pattern, (x, y))
	
	# Add a center pattern for traditional rangoli look
	if len(patterns) > 0:
		center_size = size // 5  # Smaller center pattern
		center_pattern = patterns[0].resize((center_size, center_size), Image.LANCZOS)
		center_x = (size - center_size) // 2
		center_y = (size - center_size) // 2
		
		# Paste center pattern directly for clear visibility
		canvas.paste(center_pattern, (center_x, center_y))
	
	return canvas


def generate_images(generator: DCGANGenerator, batch_size: int = 1, device: torch.device = torch.device("cpu"), seed: Optional[int] = None, color_hint: Optional[str] = None) -> List[Image.Image]:
	generator.eval()
	latent_dim = generator.net[0].in_channels  # type: ignore[attr-defined]

	if seed is not None:
		torch.manual_seed(int(seed))
		np.random.seed(int(seed))

	z = torch.randn(batch_size, latent_dim, 1, 1, device=device)
	if color_hint:
		h = abs(hash(color_hint)) % 1000 / 1000.0
		z = z + (h - 0.5) * 0.1

	with torch.no_grad():
		imgs_t = generator(z).detach()
	imgs = [_postprocess_tensor(t) for t in imgs_t]
	return imgs

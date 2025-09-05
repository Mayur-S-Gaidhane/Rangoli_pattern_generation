from __future__ import annotations

import base64
import io
import os
from typing import Optional

from flask import Flask, jsonify, render_template, request
from PIL import Image
import torch

from .generator import build_dcgan_generator, generate_images, enforce_rotational_symmetry, shift_hue_towards, upscale_and_denoise, enhance_patterns, sharpen_patterns, adjust_contrast, adjust_brightness, create_circular_rangoli, create_semicircular_rangoli, create_square_rangoli


def create_app() -> Flask:
	app = Flask(
		__name__,
		template_folder=os.path.join(os.path.dirname(__file__), "..", "templates"),
		static_folder=os.path.join(os.path.dirname(__file__), "..", "static"),
	)

	# Load generator
	model_path = os.path.join(os.path.dirname(__file__), "..", "models", "generator.pth")
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	generator = build_dcgan_generator(latent_dim=100, image_channels=3, feature_maps=64)
	if os.path.exists(model_path):
		checkpoint = torch.load(model_path, map_location=device)
		generator.load_state_dict(checkpoint)
	generator.to(device)
	generator.eval()

	@app.get("/")
	def index():
		return render_template("index.html")

	@app.post("/generate")
	def generate_endpoint():
		data = request.get_json(silent=True) or {}
		batch_size = int(data.get("batch", 1))
		seed: Optional[int] = data.get("seed")
		color_hint = data.get("color")
		reduce_noise = data.get("reduce_noise", True)
		size = int(data.get("size", 512))  # upscale size
		layout = data.get("layout", "single")  # single, circular, semicircular, square

		# Generate patterns based on layout
		if layout == "square":
			# Generate 4 patterns for square rangoli
			imgs = generate_images(
				generator,
				batch_size=4,
				device=device,
				seed=seed,
				color_hint=color_hint,
			)
		else:
			# Generate single pattern
			imgs = generate_images(
				generator,
				batch_size=1,
				device=device,
				seed=seed,
				color_hint=color_hint,
			)

		# Postprocess each pattern
		processed_patterns = []
		for img in imgs:
			# Postprocess for symmetry and stronger color impression
			processed_img = enforce_rotational_symmetry(img, folds=6)
			processed_img = shift_hue_towards(processed_img, color_hint, strength=0.6)
			processed_img = upscale_and_denoise(processed_img, out_size=256, denoise=bool(reduce_noise))

			# Enhance patterns for better visibility (gentle approach)
			processed_img = enhance_patterns(processed_img)
			processed_img = sharpen_patterns(processed_img)
			processed_img = adjust_contrast(processed_img, factor=1.1)  # Gentle contrast
			processed_img = adjust_brightness(processed_img, factor=0.9)  # Reduce brightness to prevent overexposure
			
			processed_patterns.append(processed_img)

		# Create final layout
		if layout == "square":
			final_img = create_square_rangoli(processed_patterns, size)
		else:
			# Single pattern - upscale to final size
			final_img = processed_patterns[0].resize((size, size), Image.LANCZOS)

		buffer = io.BytesIO()
		final_img.save(buffer, format="PNG")
		b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
		return jsonify({"image": f"data:image/png;base64,{b64}"})

	return app

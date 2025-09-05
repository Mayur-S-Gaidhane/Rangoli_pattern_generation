import argparse
import os
import random
from pathlib import Path
from typing import List

from PIL import Image
import imagehash


SUPPORTED_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def find_images(root: Path) -> List[Path]:
	return [p for p in root.rglob('*') if p.suffix.lower() in SUPPORTED_EXTS]


def resize_and_copy(src: Path, dst: Path, size: int = 64) -> None:
	dst.parent.mkdir(parents=True, exist_ok=True)
	with Image.open(src) as img:
		img = img.convert('RGB')
		img = img.resize((size, size))
		img.save(dst, format='PNG', optimize=True)


def build_dedup_key(img_path: Path) -> str:
	with Image.open(img_path) as img:
		img = img.convert('RGB')
		h = imagehash.phash(img)
	return str(h)


def split_dataset(files: List[Path], out_dir: Path, seed: int = 42) -> None:
	random.Random(seed).shuffle(files)
	n = len(files)
	train_n = int(0.8 * n)
	val_n = int(0.1 * n)
	train_files = files[:train_n]
	val_files = files[train_n:train_n + val_n]
	test_files = files[train_n + val_n:]

	for subset, subset_files in [('train', train_files), ('val', val_files), ('test', test_files)]:
		# Create class subdirectory for ImageFolder compatibility
		subdir = out_dir / subset / 'rangoli'
		subdir.mkdir(parents=True, exist_ok=True)
		for i, f in enumerate(subset_files):
			dst = subdir / f.name
			f.replace(dst)


def main():
	parser = argparse.ArgumentParser(description='Rangoli Scraper + Resizer + Deduper + Splitter')
	parser.add_argument('--input', required=True, help='Input dir with raw images')
	parser.add_argument('--output', required=True, help='Output dir for processed 64x64 dataset')
	parser.add_argument('--size', type=int, default=64)
	args = parser.parse_args()

	in_dir = Path(args.input)
	work_dir = Path(args.output)
	resized_dir = work_dir / 'resized'
	resized_dir.mkdir(parents=True, exist_ok=True)

	# Resize all and store temporary
	paths = find_images(in_dir)
	for p in paths:
		dst = resized_dir / (p.stem + '.png')
		resize_and_copy(p, dst, size=args.size)

	# Deduplicate by perceptual hash
	hash_to_path = {}
	unique_files: List[Path] = []
	for p in resized_dir.glob('*.png'):
		k = build_dedup_key(p)
		if k not in hash_to_path:
			hash_to_path[k] = p
			unique_files.append(p)
		else:
			p.unlink(missing_ok=True)

	# Split into train/val/test
	ds_dir = work_dir / 'dataset64'
	ds_dir.mkdir(parents=True, exist_ok=True)
	split_dataset(unique_files, ds_dir)

	print('Done. Dataset at', ds_dir)


if __name__ == '__main__':
	main()

# Rangoli Generator (Flask + DCGAN)

Generate new rangoli designs using a DCGAN generator and serve them via a Flask app. Designed to train locally and deploy inference on AWS free tier.

## Setup

### Using Miniconda (Recommended)

```bash
# Create and activate conda environment
conda create -n rangoli-generator python=3.10 -y
conda activate rangoli-generator

# Install dependencies
pip install -r requirements.txt
```

### Using Python venv (Alternative)

```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data Preprocessing

1. Gather ~200 rangoli images in `raw_images/` (from Google, Kaggle, Pinterest, etc.).
2. Run the preprocessor to resize to 64x64, dedupe, and split 80/10/10:

```bash
# Make sure you're in the conda environment
conda activate rangoli-generator

# Run preprocessing
python data_tools/preprocess.py --input raw_images --output data
```

The processed dataset will be in `data/dataset64/{train,val,test}/rangoli/` with proper class subdirectories for PyTorch ImageFolder.

## Train DCGAN (locally)

```bash
# Make sure you're in the conda environment
conda activate rangoli-generator

# Train the model
python train_dcgan.py --data data/dataset64/train --out models --epochs 20 --batch 128 --latent 100
```

This saves `models/generator.pth` used by the Flask app.

**Note:** Training on CPU will take 30-60 minutes for 20 epochs. For faster testing, use `--epochs 5`.

## Run Locally

```bash
# Make sure you're in the conda environment
conda activate rangoli-generator

# Run the Flask app
python wsgi.py
```

Open http://127.0.0.1:5000

**Note:** The app works without training (generates random images), but training improves quality significantly.

## Deploy on AWS Free Tier

- Option A: EC2 (Ubuntu t2.micro)
  - Install system deps: `sudo apt update && sudo apt install -y python3-venv nginx`
  - Clone repo, create venv, `pip install -r requirements.txt`
  - Place trained `models/generator.pth`
  - Start with Gunicorn (behind Nginx):
    ```bash
    . venv/bin/activate
    gunicorn wsgi:app --bind 0.0.0.0:8000 --workers 2 --threads 2 --preload
    ```
  - Configure Nginx to reverse-proxy `server_name` to `127.0.0.1:8000`.

- Option B: Elastic Beanstalk (Python platform)
  - Zip the repo (include `Procfile`, `requirements.txt`, `models/generator.pth`)
  - Create new EB app and environment (t2.micro), upload zip, deploy.

## Optional Color Conditioning

The UI lets users pick a color hint which slightly perturbs the noise vector to bias outputs. For true conditional GANs, extend the model with class/color embeddings.

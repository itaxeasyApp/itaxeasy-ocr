#!/usr/bin/env bash

# Update and install required system packages
apt-get update && apt-get install -y \
  tesseract-ocr \
  libtesseract-dev \
  libleptonica-dev \
  lsb-release

# Optional: Install additional language packs for Tesseract
apt-get install -y tesseract-ocr-eng tesseract-ocr-hin  # For English and Hindi

# Install Python dependencies
pip install -r requirements.txt

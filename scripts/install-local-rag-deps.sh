#!/usr/bin/env bash
set -euo pipefail
if ! command -v apt-get >/dev/null 2>&1; then
  echo "This installer supports Debian, Kali Linux, and Ubuntu (apt-get)." >&2
  echo "Install Tesseract OCR and tur/eng language packs with your OS package manager." >&2
  exit 2
fi
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-tur tesseract-ocr-eng
tesseract --list-langs

"""Kaggle kernel: tagger features for EVERY FMA-medium track (all licences, ~25k clips, 16
top-level genres) for the genre-head retrain. Testing build: the shipped default stays the
commercial-licence subset. Runs infra/kaggle/features/extract_features.py from the repo."""

import os
import runpy
import subprocess

os.environ.update(FMA_LICENCES="all", FMA_OUT="fma_all_features.npz", SKIP_OPENMIC="1")
REPO = "https://github.com/kumardhruv88/AI-music-generator"
subprocess.run(["git", "clone", "--depth", "1", REPO, "/kaggle/temp/repo"], check=True)
runpy.run_path("/kaggle/temp/repo/infra/kaggle/features/extract_features.py", run_name="__main__")

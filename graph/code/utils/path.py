"""Paths to the data, model, log, result and mask folders."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(REPO_ROOT, "data")
MODEL_DIR = os.path.join(REPO_ROOT, "model")
LOG_DIR = os.path.join(REPO_ROOT, "logs")
RESULT_DIR = os.path.join(REPO_ROOT, "results")
MASK_DIR = os.path.join(REPO_ROOT, "mask")

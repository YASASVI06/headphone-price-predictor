"""
Configuration for 100 products
"""

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories
for dir_path in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True, parents=True)

# File paths
DB_PATH = DATA_DIR / "headphones.db"
CSV_PATH = DATA_DIR / "headphones_100.csv"
MODEL_PATH = MODELS_DIR / "price_predictor.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"

# Scraping config - EXACTLY 100 products
TARGET_PRODUCTS = 100
MAX_PAGES = 20

# Model config
TEST_SIZE = 0.2
RANDOM_STATE = 42
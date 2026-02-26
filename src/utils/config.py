import os 
import tensorflow as tf
from dotenv import load_dotenv
import joblib


load_dotenv(override=True)

APP_NAME = os.getenv("APP_NAME", "INTEL Classification")
VERSION = os.getenv("VERSION")
API_SECRET_KEY = os.getenv("API_SECRET_KEY")


src_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


model = tf.keras.models.load_model(os.path.join(src_path, "assets", "model.keras"))

idx_to_label = joblib.load(os.path.join(src_path, "assets", "idx2label.joblib"))
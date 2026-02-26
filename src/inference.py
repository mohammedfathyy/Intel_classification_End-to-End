from PIL import Image
from src.utils.config import model, idx_to_label
import numpy as np
import io
from typing import Union, List
import tensorflow as tf

class ImageClassifier:
    """Class for image classification operations""" 
    def __init__(self, model=model, idx2label=idx_to_label, target_size=(100, 100)):
        self.model = model
        self.idx2label = idx2label
        self.target_size = target_size

    def Predict(self, image_data: Union[str, bytes]) -> np.ndarray:

        try:
            if isinstance(image_data, str):
                # Load image from file path
                image = tf.keras.preprocessing.image.load_img(
                    image_data, 
                    target_size=self.target_size
                )
            else:
                # Load image from bytes
                image = tf.keras.preprocessing.image.load_img(
                    io.BytesIO(image_data),
                    target_size=self.target_size
                )
                

            img = tf.keras.preprocessing.image.img_to_array(image)
            img = np.expand_dims(img, axis=0)
            img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
            pred = self.model.predict(img).argmax()

            return {
                'class_index': int(pred),
                'class_name': self.idx2label[pred],
                'confidence': float(self.model.predict(img)[0][pred] * 100)
            }
        
        except Exception as e:
            raise ValueError(f"Image processing failed: {str(e)}")
        
_classifier = ImageClassifier()

def Predict(image_data: Union[str, bytes]) -> dict:
        return _classifier.Predict(image_data)
        



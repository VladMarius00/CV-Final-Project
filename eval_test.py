# eval_test.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path

DATA_DIR = Path("data/processed")
IMG_SIZE = (224,224)
BATCH = 32

test_datagen = ImageDataGenerator(preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input)
test_gen = test_datagen.flow_from_directory(DATA_DIR / "test", target_size=IMG_SIZE, batch_size=BATCH, class_mode="binary", shuffle=False)

model = tf.keras.models.load_model("mask_detector_final.h5")
preds = model.predict(test_gen, verbose=1)
import numpy as np
pred_labels = (preds.flatten() >= 0.5).astype(int)
true_labels = test_gen.classes
acc = (pred_labels == true_labels).mean()
print("Test accuracy:", acc)

"""Report accuracy, precision, recall and F1-score on the test set."""
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from preprocess import CLASS_NAMES
from train import load

model = tf.keras.models.load_model("models/plant_disease_model.keras")
true, predicted = [], []
for images, labels in load("test", False):
    true.extend(labels.numpy())
    predicted.extend(np.argmax(model.predict(images, verbose=0), axis=1))
labels = list(range(len(CLASS_NAMES)))
print(classification_report(true, predicted, labels=labels, target_names=CLASS_NAMES, digits=4, zero_division=0))
print(confusion_matrix(true, predicted, labels=labels))

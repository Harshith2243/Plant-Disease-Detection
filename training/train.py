"""Train a MobileNetV2 transfer-learning model."""
import argparse, json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers
from preprocess import CLASS_NAMES

SIZE = (224, 224)


def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        f"dataset/{split}", class_names=CLASS_NAMES, image_size=SIZE,
        batch_size=32, shuffle=shuffle, seed=42)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--weights", default="imagenet")
    args = parser.parse_args()
    train_ds = load("train", True).prefetch(tf.data.AUTOTUNE)
    val_ds = load("validation", False).prefetch(tf.data.AUTOTUNE)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*SIZE, 3), include_top=False,
        weights=None if args.weights == "none" else args.weights)
    base.trainable = False
    inputs = layers.Input((*SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)          # augmentation
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.RandomContrast(0.1)(x)
    x = layers.Rescaling(1 / 127.5, offset=-1)(x)        # normalize to [-1, 1]
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])

    Path("models").mkdir(exist_ok=True)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    model.save("models/plant_disease_model.keras")
    Path("models/class_names.json").write_text(json.dumps(CLASS_NAMES, indent=2))


if __name__ == "__main__":
    main()

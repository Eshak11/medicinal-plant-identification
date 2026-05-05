import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import os
import json


def train_medicinal_plant_model():

    # 📂 FIXED DATASET PATH
    data_dir = "Dataset/train"   # make sure this folder exists

    if not os.path.exists(data_dir):
        raise Exception(f"❌ Dataset not found at {data_dir}")

    # 🔄 DATA GENERATOR
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True
    )

    train = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=16,   # 🔥 reduce memory issues
        class_mode='categorical',
        subset='training'
    )

    val = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=16,
        class_mode='categorical',
        subset='validation'
    )

    print("🌿 Classes:", train.class_indices)

    # 🧠 PRETRAINED MODEL
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )

    base_model.trainable = False

    # 🔥 CUSTOM MODEL
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(train.num_classes, activation='softmax')(x)

    model = models.Model(inputs=base_model.input, outputs=outputs)

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # 🛑 EARLY STOPPING
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )

    print("🚀 Training Started...")

    # 🚀 TRAIN
    history = model.fit(
        train,
        validation_data=val,
        epochs=10,
        callbacks=[early_stop]
    )

    # 📁 CREATE FOLDERS
    os.makedirs("models", exist_ok=True)
    os.makedirs("static/images", exist_ok=True)

    # 💾 SAVE MODEL
    model.save("models/medicinal_plant_model.h5")

    # 📊 ACCURACY
    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]

    with open("models/accuracy.json", "w") as f:
        json.dump({
            "train_accuracy": float(train_acc),
            "validation_accuracy": float(val_acc)
        }, f)

    # 📈 GRAPH
    plt.figure()
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history['val_accuracy'], label='Validation')
    plt.legend()
    plt.title("Accuracy")

    graph_path = "static/images/accuracy.png"
    plt.savefig(graph_path)
    plt.close()

    print("✅ Training Completed Successfully")

    return train_acc, val_acc, graph_path


if __name__ == "__main__":
    train_medicinal_plant_model()
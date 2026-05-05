import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
import os
import matplotlib.pyplot as plt


def train_medicinal_plant_model():

    # 📂 Dataset Path (Medicinal Plant Dataset)
    data_dir = "dataset/medicinal_plants/"   # 🔥 UPDATE THIS PATH

    # 🔄 Data Augmentation
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=25,
        zoom_range=0.25,
        horizontal_flip=True,
        shear_range=0.2
    )

    train = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )

    val = datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )

    print("🌿 Classes:", train.class_indices)

    # 🧠 IMPROVED CNN MODEL
    model = models.Sequential([

        layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),

        layers.Conv2D(128, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2,2),

        layers.Flatten(),

        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),

        layers.Dense(train.num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # 🛑 Early Stopping
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )

    # 🚀 Train Model
    history = model.fit(
        train,
        validation_data=val,
        epochs=20,
        callbacks=[early_stop]
    )

    # 📁 Create folders
    os.makedirs("models", exist_ok=True)
    os.makedirs("static/images", exist_ok=True)

    # 💾 Save Model
    model.save("models/medicinal_plant_model.h5")

    # 📊 Plot Accuracy Graph
    plt.figure()
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Medicinal Plant Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    graph_path = "static/images/accuracy.png"
    plt.savefig(graph_path)
    plt.close()

    # 📊 Final Accuracy
    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]

    print("✅ Model Trained Successfully")
    print("Train Accuracy:", train_acc)
    print("Validation Accuracy:", val_acc)

    return round(train_acc, 2), round(val_acc, 2), graph_path


if __name__ == "__main__":
    print("🌿 Training Medicinal Plant Identification Model...")
    train_medicinal_plant_model()
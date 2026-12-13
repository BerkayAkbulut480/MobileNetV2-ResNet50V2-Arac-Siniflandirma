"""
Modifiye Edilmiş ve Standart Araçların Sınıflandırılmasında Hibrit Derin Öğrenme Yaklaşımı:
MobileNetV2 ve ResNet50V2 Entegrasyonu

Yazar: Berkay Akbulut
Kurum: Balıkesir Üniversitesi, Balıkesir Meslek Yüksekokulu, Bilgisayar Programcılığı Bölümü
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, ResNet50V2
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Concatenate, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import roc_curve, auc, classification_report, confusion_matrix

# Hiperparametreler ve Sabitler
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.0001
DATASET_DIR = "dataset"  # Alt klasörler: 'standart' (143 görsel) ve 'modifiyeli' (150 görsel)


def create_data_generators(dataset_dir: str):
    """Veri artırma (Data Augmentation) ve %70 eğitim / %30 doğrulama ayrımı."""
    datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        brightness_range=[0.5, 1.3],
        horizontal_flip=True,
        validation_split=0.30,
    )

    train_gen = datagen.flow_from_directory(
        dataset_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_gen = datagen.flow_from_directory(
        dataset_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        shuffle=False,
        seed=42,
    )
    return train_gen, val_gen


def build_hybrid_model(input_shape=(224, 224, 3)) -> Model:
    """Paralel MobileNetV2 + ResNet50V2 hibrit transfer öğrenme mimarisi."""
    inputs = Input(shape=input_shape)

    # Kol 1: MobileNetV2 (hafif ve hızlı genel silüet çıkarımı)
    mobilenet_base = MobileNetV2(weights="imagenet", include_top=False, input_tensor=inputs)
    mobilenet_base.trainable = False
    x1 = GlobalAveragePooling2D(name="mobilenet_gap")(mobilenet_base.output)

    # Kol 2: ResNet50V2 (derin katmanlarla ince modifikasyon detayları)
    resnet_base = ResNet50V2(weights="imagenet", include_top=False, input_tensor=inputs)
    resnet_base.trainable = False
    x2 = GlobalAveragePooling2D(name="resnet_gap")(resnet_base.output)

    # Özellik Birleştirme ve Sınıflandırma Katmanları
    merged = Concatenate(name="hybrid_concat")([x1, x2])
    x = Dense(256, activation="relu")(merged)
    x = Dropout(0.5)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation="sigmoid", name="output")(x)

    model = Model(inputs=inputs, outputs=outputs, name="Hybrid_MobileNetV2_ResNet50V2")
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_training_history(history_df: pd.DataFrame, save_path="Figur1_Egitim_Grafikleri.png"):
    """Eğitim ve doğrulama doğruluk/kayıp grafiklerini kaydeder."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(history_df["accuracy"], label="Eğitim Doğruluğu")
    ax1.plot(history_df["val_accuracy"], label="Doğrulama Doğruluğu")
    ax1.set_title("Model Doğruluk Değişimi")
    ax1.set_xlabel("Epok")
    ax1.set_ylabel("Doğruluk")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history_df["loss"], label="Eğitim Kaybı")
    ax2.plot(history_df["val_loss"], label="Doğrulama Kaybı")
    ax2.set_title("Model Kayıp Değişimi")
    ax2.set_xlabel("Epok")
    ax2.set_ylabel("Kayıp")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def evaluate_roc(model: Model, val_gen, save_path="Figur2_ROC_Egrisi.png"):
    """Doğrulama seti üzerinde ROC-AUC eğrisini hesaplar ve çizer."""
    val_gen.reset()
    y_true = val_gen.classes
    y_scores = model.predict(val_gen).ravel()

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    print(f"Hesaplanan ROC-AUC Skoru: {roc_auc:.3f}")

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f"Hibrit Model (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Rastgele (AUC = 0.500)")
    plt.xlabel("Yanlış Pozitif Oranı (FPR)")
    plt.ylabel("Doğru Pozitif Oranı (TPR)")
    plt.title("ROC Eğrisi")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    if os.path.exists(DATASET_DIR):
        train_generator, val_generator = create_data_generators(DATASET_DIR)
        hybrid_model = build_hybrid_model()
        hybrid_model.summary()

        history = hybrid_model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=EPOCHS,
        )

        hist_df = pd.DataFrame(history.history)
        hist_df.to_csv("Egitim_Gecmisi_Tablosu.csv", index=False)
        plot_training_history(hist_df)
        evaluate_roc(hybrid_model, val_generator)
        hybrid_model.save("hybrid_vehicle_classifier.keras")
    else:
        print("Veri seti klasörü ('dataset/') bulunamadı. Mevcut eğitim geçmişi grafikleri çiziliyor...")
        if os.path.exists("Egitim_Gecmisi_Tablosu.csv"):
            hist_df = pd.read_csv("Egitim_Gecmisi_Tablosu.csv")
            plot_training_history(hist_df)

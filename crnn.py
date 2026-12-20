import pandas as pd
import numpy as np
import time
import random
import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import cv2

import common # mój moduł z powszechnymi funkcjami i stałymi
from pre_trained_models import ResNetEncoder

class CRNNEncoder(nn.Module):
    """Główny trzon sieci wyciągający cechy (Backbone)."""
    def __init__(self, embedding_dim=128, dropout_p=0.0):
        super(CRNNEncoder, self).__init__()
        
        # Ekstrakcja cech z obrazu (CNN)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)), # wys: 32 -> 16
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)), # wys: 16 -> 8
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(16, 1))  # Sprowadza wysokość do 1 px
        )
        
        # Analiza sekwencji czasowej (BiLSTM)
        self.lstm = nn.LSTM(
            input_size=128, 
            hidden_size=64, 
            num_layers=2, 
            bidirectional=True, 
            batch_first=True,
            dropout=dropout_p
        )
        
        # Końcowy wektor cech (embedding)
        self.fc_embedding = nn.Linear(128, embedding_dim)

    def forward(self, x):
        features = self.cnn(x)                # [Batch, 128, 1, Szerokość']
        # print(features)
        features = features.squeeze(2)        # [Batch, 128, Szerokość']
        features = features.permute(0, 2, 1)  # [Batch, Szerokość', 128]
        
        lstm_out, _ = self.lstm(features)     # [Batch, Szerokość', 128]
        
        # Agregacja po czasie (uśrednienie po zmiennej szerokości)
        embedding = torch.mean(lstm_out, dim=1) # [Batch, 128]
        
        # Wektor wyjściowy stylistyki pisma
        output = self.fc_embedding(embedding)   # [Batch, embedding_dim]
        return output
    
    def get_dropout_value(self):
        return self.lstm.dropout

    def set_dropout_value(self, dropout_p):
        self.lstm.dropout = dropout_p


class PretrainCRNNClassifier(nn.Module):
    """Pełny model z nagłówkiem klasyfikacyjnym używany TYLKO do pre-trainingu."""
    def __init__(self, num_classes, embedding_dim=128, dropout_p=0.0):
        super(PretrainCRNNClassifier, self).__init__()
        self.encoder = CRNNEncoder(embedding_dim=embedding_dim, dropout_p=dropout_p)
        # Klasyfikator rzutujący embedding na liczność autorów
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        embedding = self.encoder(x)
        logits = self.classifier(embedding)
        return logits, embedding

class PretrainResnetClassifier(nn.Module):
    """Pełny model z nagłówkiem klasyfikacyjnym używany TYLKO do pre-trainingu."""
    def __init__(self, num_classes, embedding_dim=128, dropout_p=0.0):
        super(PretrainResnetClassifier, self).__init__()
        self.encoder = ResNetEncoder(embedding_dim=embedding_dim, dropout_p=dropout_p)
        # Klasyfikator rzutujący embedding na liczność autorów
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        embedding = self.encoder(x)
        logits = self.classifier(embedding)
        return logits, embedding
    
class PretrainResnetClassifier_WithDropout(nn.Module):
    """Pełny model z nagłówkiem klasyfikacyjnym używany TYLKO do pre-trainingu."""
    def __init__(self, num_classes, embedding_dim=128, dropout_p=0.5):
        super(PretrainResnetClassifier_WithDropout, self).__init__()
        self.encoder = ResNetEncoder(embedding_dim=embedding_dim, dropout_p=dropout_p)
        # Klasyfikator rzutujący embedding na liczność autorów
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        embedding = self.encoder(x)
        logits = self.classifier(embedding)
        return logits, embedding

def collate_fn_pad(batch):
    """
    Funkcja łącząca próbki o RÓŻNYCH SZEROKOŚCIACH w jeden batch za pomocą paddingu.
    Gdy robimy batch > 1, obrazy wewnątrz batcha muszą mieć równy rozmiar.
    """
    images, labels = zip(*batch)
    
    # Znajdź maksymalną szerokość w danym batchu
    max_width = max(img.shape[2] for img in images)
    
    padded_images = []
    for img in images:
        pad_width = max_width - img.shape[-1]
        # Dopełniamy zerami z prawej strony: (pad_left, pad_right, pad_top, pad_bottom)
        padded_img = nn.functional.pad(img, (0, pad_width, 0, 0), value=0)
        padded_images.append(padded_img)
        
    return torch.stack(padded_images), torch.tensor(labels)

class HandwritingDataset(Dataset):
    """
    Sztuczny dataset do celów demonstracyjnych.
    Generuje obrazy o STAŁEJ WYSOKOŚCI (32px), ale ZMIENNEJ SZEROKOŚCI.
    """
    def __init__(self, df):
        self.df = df
        
    def __len__(self):
        return self.df.shape[0]

    def __getitem__(self, idx):
        author_id = self.df.iloc[idx]["user_class"]
        image_path = self.df.iloc[idx]["word_path"]
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Nie można odczytać obrazu: {image_path}")

        image_tensor = torch.from_numpy(image.astype(np.float32) / 255.0)
        image_tensor = image_tensor.unsqueeze(0)  # [1, Wysokość, Szerokość]

        return image_tensor, torch.tensor(int(author_id), dtype=torch.long)

class CachedHandwritingDataset(Dataset):
    def __init__(self, df):
        # Konwertujemy kolumny na natywne listy (błyskawiczny dostęp)
        self.labels = df["user_class"].astype(int).tolist()
        paths = df["word_path"].tolist()
        
        print("Wczytywanie całego zbioru do pamięci RAM...")
        self.images = []
        for p in paths:
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Błąd odczytu: {p}")
            # Normalizujemy i zamieniamy na tensor od razu
            tensor_img = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
            self.images.append(tensor_img)
        print("Wczytano do pamięci RAM!")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Dostęp natychmiastowy z pamięci RAM (O(1))
        return self.images[idx], torch.tensor(self.labels[idx], dtype=torch.long)


def _remap_class_labels(df_train, df_test):
    class_to_index = {
        class_id: index
        for index, class_id in enumerate(sorted(df_train["user_class"].unique()))
    }
    unseen_test_classes = set(df_test["user_class"].unique()) - set(class_to_index)
    if unseen_test_classes:
        raise ValueError(
            "Zbiór testowy zawiera klasy nieobecne w treningowym: "
            f"{sorted(unseen_test_classes)}"
        )

    df_train = df_train.copy()
    df_test = df_test.copy()
    df_train["user_class"] = df_train["user_class"].map(class_to_index)
    df_test["user_class"] = df_test["user_class"].map(class_to_index)
    return df_train, df_test


def save_checkpoint(path, epoch, max_epochs, model, optimizer, metrics, generator):
    """Zapisuje kompletny stan pre-trainingu po ukończonej epoce."""
    checkpoint = {
        "epoch": epoch,
        "max_epochs": max_epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "dataloader_generator_state": generator.get_state(),
    }
    torch.save(checkpoint, path)


def save_session_settings(path, settings):
    """Zapisuje ustawienia użyte podczas sesji treningowej."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2, ensure_ascii=False)


def load_checkpoint(path, model, optimizer, generator):
    """Wczytuje ostatni kompletny stan pre-trainingu."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    torch.set_rng_state(checkpoint["torch_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    generator.set_state(checkpoint["dataloader_generator_state"])

    return checkpoint["epoch"], checkpoint.get("max_epochs"), checkpoint.get("metrics", [])


def evaluate_pretrain(
    df_test,
    checkpoint_path,
    model=PretrainResnetClassifier,
    batch_size=8,
    results_path=None,
):
    """Ocenia klasyfikator i zapisuje metryki do pliku JSON."""
    if df_test is None or df_test.empty:
        raise ValueError("df_test musi zawierać co najmniej jedną próbkę.")
    if batch_size < 1:
        raise ValueError("batch_size musi być większy od zera.")

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint musi zawierać klucz 'model_state_dict'.")

    model_state = checkpoint["model_state_dict"]
    classifier_weights = model_state.get("classifier.weight")
    if not isinstance(classifier_weights, torch.Tensor) or classifier_weights.ndim != 2:
        raise ValueError("Checkpoint nie zawiera wag nagłówka klasyfikacyjnego.")

    model_instance = model(
        num_classes=classifier_weights.shape[0],
        embedding_dim=classifier_weights.shape[1],
        dropout_p=0.0,
    )
    model_instance.load_state_dict(model_state)
    model_instance.eval()

    test_dataloader = DataLoader(
        HandwritingDataset(df_test),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn_pad,
    )
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_dataloader:
            logits, _ = model_instance(images)
            loss = criterion(logits, labels)
            running_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    results = {
        "test_loss": running_loss / total,
        "test_accuracy": correct / total * 100,
    }
    results_path = (
        Path(results_path)
        if results_path is not None
        else checkpoint_path.with_name(f"{checkpoint_path.stem}_evaluation.json")
    )
    if results_path.resolve() == checkpoint_path.resolve():
        raise ValueError("results_path nie może wskazywać na plik checkpointu.")

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    return results


def train_pretrain(
    df_train=None,
    df_test=None,
    embedding_dim = 128,   # Rozmiar docelowego wektora cech
    batch_size = 8,
    max_epochs = 10,
    patience = 5,
    learning_rate = 1e-3,
    dropout_p = 0.0,
    weight_decay = 0.0,
    save_dir = None,
    model = None
):
    if patience < 1:
        raise ValueError("patience musi być większe od zera.")
    
    # =============================================
    # Prepare output directories
    # =============================================
    #region Prepare output directories
    new_session = False
    if save_dir is None:
        # training_crnn_[model]_[encoder]_[optimizer]_[date]
        output_dir = Path(f"training_crnn_{type(model).__name__}_{type(model.encoder).__name__}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        output_dir.mkdir(parents=True, exist_ok=True)
        
    else:
        output_dir = Path(save_dir)
        if not output_dir.is_dir():
            output_dir.mkdir(parents=True, exist_ok=True)
            new_session = True

    checkpoints_dir = output_dir / "checkpoints"
    if not checkpoints_dir.exists():
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
    
    latest_checkpoint = output_dir / "latest.pt"
    best_checkpoint = output_dir / "best.pt"
    best_encoder_path = output_dir / "encoder_pretrained_best.pth"
    metrics_path = output_dir / "metrics.csv"
    settings_path = output_dir / "session_settings.json"
    
    #endregion
    
    # =============================================
    # Load the dataset
    # =============================================
    #region
    if df_train is None or df_test is None:
        raise ValueError("df_train i df_test muszą być dostarczone. Nie można wczytać domyślnego zbioru danych.")
    
    df_train, df_test = _remap_class_labels(df_train, df_test)

    train_dataset = HandwritingDataset(df_train)
    test_dataset = HandwritingDataset(df_test)
    
    generator = torch.Generator().manual_seed(common.GLOBAL_SEED)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collate_fn_pad)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, generator=generator, collate_fn=collate_fn_pad)

    #endregion
    
    # =============================================
    # Initialize classifier and training components
    # =============================================
    #region
    
    # Inicjalizacja modelu, funkcji straty i optymalizatora
    if model is None:
        model = PretrainResnetClassifier(num_classes=len(df_train["user_class"].unique()), embedding_dim=embedding_dim, dropout_p=dropout_p)
    else:
        model = model(num_classes=len(df_train["user_class"].unique()), embedding_dim=embedding_dim, dropout_p=dropout_p)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    #endregion
    
        
    # =============================================
    # Prepare output directories and handle resuming from checkpoint
    # =============================================
    #region

    if not new_session and settings_path.exists():
        with settings_path.open("r", encoding="utf-8") as file:
            session_settings = json.load(file)
        max_epochs = session_settings["max_epochs"]
        patience = session_settings.get("patience", patience)

    if new_session:
        session_settings = {
            "max_epochs": max_epochs,
            "patience": patience,
            "embedding_dim": embedding_dim,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "dropout_p": dropout_p,
            "dataset": type(train_dataset).__name__,
            "model": type(model).__name__,
            "encoder": type(model.encoder).__name__,
            "criterion": type(criterion).__name__,
            "optimizer": type(optimizer).__name__,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "enable_parameter_override": False,
            "parameter_overrides": {},
        }
        save_session_settings(settings_path, session_settings)

    if not new_session:
        if not latest_checkpoint.exists():
            raise FileNotFoundError(f"Nie znaleziono checkpointu: {latest_checkpoint}")

        start_epoch = 0
        metrics_history = []
        # Sprawdzenie czy należy nadpisać parametry
        if settings_path.exists():
            with settings_path.open("r", encoding="utf-8") as file:
                session_settings = json.load(file)
            start_epoch, checkpoint_max_epochs, metrics_history = load_checkpoint(
                latest_checkpoint,
                model,
                optimizer,
                generator,
            )
            
            if session_settings.get("enable_parameter_override", False):
                overrides = session_settings.get("parameter_overrides", {})
                if overrides:
                    print("\n=== NADPISYWANIE PARAMETRÓW ===")
                    batch_size_changed = False
                    
                    if "max_epochs" in overrides:
                        old_val = max_epochs
                        max_epochs = overrides["max_epochs"]
                        print(f"max_epochs: {old_val} -> {max_epochs}")
                    if "patience" in overrides:
                        old_val = patience
                        patience = overrides["patience"]
                        print(f"patience: {old_val} -> {patience}")
                    if "embedding_dim" in overrides:
                        old_val = embedding_dim
                        embedding_dim = overrides["embedding_dim"]
                        print(f"embedding_dim: {old_val} -> {embedding_dim}")
                    if "batch_size" in overrides:
                        old_val = batch_size
                        batch_size = overrides["batch_size"]
                        batch_size_changed = True
                        print(f"batch_size: {old_val} -> {batch_size}")
                    if "learning_rate" in overrides:
                        old_val = learning_rate
                        learning_rate = overrides["learning_rate"]
                        print(f"learning_rate: {old_val} -> {learning_rate}")
                        # Zaktualizuj optimizer
                        for param_group in optimizer.param_groups:
                            param_group['lr'] = learning_rate
                    if "dropout_p" in overrides:
                        old_val = dropout_p
                        dropout_p = overrides["dropout_p"]
                        print(f"dropout_p: {old_val} -> {dropout_p}")
                        model.encoder.set_dropout_value(dropout_p)
                    if "weight_decay" in overrides:
                        old_val = weight_decay
                        weight_decay = overrides["weight_decay"]
                        print(f"weight_decay: {old_val} -> {weight_decay}")
                        # Zaktualizuj optimizer
                        for param_group in optimizer.param_groups:
                            param_group['weight_decay'] = weight_decay
                    print("==========================\n")
                    
                    # Jeśli batch_size się zmienił, stwórz nowe dataloadery
                    if batch_size_changed:
                        print(f"Rekonstrukcja dataloaderów z nowym batch_size={batch_size}")
                        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, collate_fn=collate_fn_pad)
                        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, generator=generator, collate_fn=collate_fn_pad)
                        print("Dataloadery zostały zaktualizowane.\n")

        print(f"Wznowiono pre-training od epoki {start_epoch + 1}.")
        
    #endregion
        
    # =============================================
    # Learning loop
    # =============================================
    #region

    if new_session:
        start_epoch = 0
        metrics_history = []

    best_test_accuracy = float("-inf")
    epochs_without_improvement = 0
    best_epoch = None
    for past_metrics in metrics_history:
        if past_metrics["test_accuracy"] > best_test_accuracy:
            best_test_accuracy = past_metrics["test_accuracy"]
            best_epoch = past_metrics["epoch"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

    if best_epoch is not None and not best_checkpoint.exists():
        best_epoch_checkpoint = checkpoints_dir / f"checkpoint_epoch_{best_epoch:03d}.pt"
        if not best_epoch_checkpoint.exists():
            raise FileNotFoundError(
                f"Nie znaleziono checkpointu najlepszej epoki: {best_epoch_checkpoint}"
            )
        torch.save(
            torch.load(best_epoch_checkpoint, map_location="cpu", weights_only=False),
            best_checkpoint,
        )

    if best_checkpoint.exists() and not best_encoder_path.exists():
        best_state = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
        best_encoder_state = {
            key[len("encoder."):]: value
            for key, value in best_state["model_state_dict"].items()
            if key.startswith("encoder.")
        }
        torch.save(best_encoder_state, best_encoder_path)
    
    print("--- ROZPOCZĘCIE ETAPU PRE-TRAININGU ---")
    model.train()
    
    for epoch in range(start_epoch, max_epochs):
        if epochs_without_improvement >= patience:
            print(f"Early stopping: brak poprawy przez {patience} kolejnych epok.")
            break
        
        running_loss = 0.0
        correct = 0
        total = 0

        # ===== train =====
        model.train()
        train_epoch_start_time = time.time()
        
        for batch_idx, (images, labels) in enumerate(train_dataloader):
            optimizer.zero_grad()
            
            # Przepływ w przód
            logits, _ = model(images)
            loss = criterion(logits, labels)
            
            # Przepływ wsteczny
            loss.backward()
            optimizer.step()

            # Metryki
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_epoch_time = time.time() - train_epoch_start_time
        
        train_epoch_loss = running_loss / total
        train_epoch_acc = (correct / total) * 100
        
        # ===== test =====
        model.eval()
        test_epoch_start_time = time.time()
        
        with torch.no_grad():
            test_running_loss = 0.0
            test_correct = 0
            test_total = 0

            for images, labels in test_dataloader:
                logits, _ = model(images)
                loss = criterion(logits, labels)

                test_running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(logits, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()

            test_epoch_loss = test_running_loss / test_total
            test_epoch_acc = (test_correct / test_total) * 100
        
        test_epoch_time = time.time() - test_epoch_start_time
        
        try:
            dropout_value = model.encoder.get_dropout_value()
        except AttributeError:
            dropout_value = 0.0
        # ===== metrics =====
        epoch_metrics = {
            "epoch": epoch + 1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "weight_decay": optimizer.param_groups[0]["weight_decay"],
            "dropout_p": dropout_value,
            "train_loss": train_epoch_loss,
            "train_accuracy": train_epoch_acc,
            "train_time_seconds": train_epoch_time,
            "test_loss": test_epoch_loss,
            "test_accuracy": test_epoch_acc,
            "test_time_seconds": test_epoch_time,
        }
        metrics_history.append(epoch_metrics)

        improved = test_epoch_acc > best_test_accuracy
        if improved:
            best_test_accuracy = test_epoch_acc
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        pd.DataFrame(metrics_history).to_csv(metrics_path, index=False)
        save_checkpoint(
            checkpoints_dir / f"checkpoint_epoch_{epoch + 1:03d}.pt",
            epoch + 1,
            max_epochs,
            model,
            optimizer,
            metrics_history,
            generator,
        )
        save_checkpoint(
            latest_checkpoint,
            epoch + 1,
            max_epochs,
            model,
            optimizer,
            metrics_history,
            generator,
        )
        if improved:
            save_checkpoint(
                best_checkpoint,
                epoch + 1,
                max_epochs,
                model,
                optimizer,
                metrics_history,
                generator,
            )
            torch.save(model.encoder.state_dict(), best_encoder_path)

        print(f"Epoka [{epoch+1}/{max_epochs}] TRAIN | Straty (Loss): {train_epoch_loss:.4f} | Dokładność (Acc): {train_epoch_acc:.2f}% | Czas: {train_epoch_time:.2f}s")
        print(f"Epoka [{epoch+1}/{max_epochs}] TEST | Straty (Loss): {test_epoch_loss:.4f} | Dokładność (Acc): {test_epoch_acc:.2f}% | Czas: {test_epoch_time:.2f}s")
        if epochs_without_improvement >= patience:
            print(f"Early stopping: brak poprawy przez {patience} kolejnych epok.")

    #endregion
        
    # =============================================
    # Return final encoder weights and save them
    # =============================================

    print("\n--- ZAKOŃCZONO PRE-TRAINING ---")

    if best_checkpoint.exists():
        best_state = torch.load(best_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(best_state["model_state_dict"])
        print(f"Najlepsza dokładność testowa: {best_test_accuracy:.2f}% (epoka {best_epoch}).")
        torch.save(model.encoder.state_dict(), best_encoder_path)

    torch.save(model.encoder.state_dict(), output_dir / "encoder_pretrained.pth")
    print(f"Zapisano wagi wyuczonego enkodera w folderze: '{output_dir}'")

    return model.encoder

if __name__ == "__main__":
    df_words = pd.read_parquet("df_words_preprocessed.parquet")
        
    classes = sorted(df_words["user_class"].unique())
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    df_words["user_class"] = df_words["user_class"].map(class_to_idx)
    
    df_train, df_val, df_test = common.get_subsets(df_words, test_size=0.2, val_size=0.20)
    train_pretrain(df_train=df_train, df_test=df_val)

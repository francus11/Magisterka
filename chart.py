import matplotlib.pyplot as plt
import pandas as pd

def load_data(file_path):
    data = pd.read_csv(file_path)
    return data

def plot_training_history(history, save_to_file=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot loss
    axes[0].plot(history['train_loss'], label='Training Loss')
    axes[0].plot(history['val_loss'], label='Validation Loss')
    if 'loss' in history:
        axes[0].plot(history['train_loss'], label='Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot accuracy
    axes[1].plot(history['train_accuracy'], label='Training Accuracy')
    axes[1].plot(history['val_accuracy'], label='Validation Accuracy')
    if 'accuracy' in history:
        axes[1].plot(history['train_accuracy'], label='Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    plot_training_history(load_data("training_crnn_PretrainCRNNClassifier_CRNNEncoder_Adam_20260902_203211 copy/metrics.csv"))
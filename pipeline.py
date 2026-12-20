import torch
from siamese import train_siamese, evaluate_siamese
from pre_trained_models import ResNetEncoder
from crnn import train_pretrain, evaluate_pretrain
from crnn import PretrainResnetClassifier
import crnn
import common
import pandas as pd


def get_name_with_timestamp(base_name):
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{base_name}_{timestamp}"


# ===== subsets =====
def get_dataframe():
    df_words = pd.read_parquet("df_words_preprocessed.parquet")
        
    classes = sorted(df_words["user_class"].unique())
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    df_words["user_class"] = df_words["user_class"].map(class_to_idx)
    
    return df_words

def get_subsets_classification():
    df = get_dataframe()
    df_train_val, _, df_test = common.get_balanced_disjoint_subsets(df, test_size=0.1, val_size=0.0)
    df_train, df_val = common.get_subsets(df_train_val, test_size=0.33, val_size=0.0)
    return df_train, df_val, df_test

def get_subsets_siamese():
    df = get_dataframe()
    df_train_val, _, df_test = common.get_balanced_disjoint_subsets(df, test_size=0.1, val_size=0.0)
    df_train, df_val, _ = common.get_balanced_disjoint_subsets(df_train_val, test_size=0.0, val_size=0.33)
    return df_train, df_val, df_test


# ===== Classifier Training Functions =====
def classifier_training_CRNN():
    df_train, df_val, df_test = get_subsets_classification()
    save_dir = "training/classifier/CRNN"
    # save_dir = get_name_with_timestamp(save_dir)
    model = crnn.PretrainCRNNClassifier
    train_pretrain(df_train=df_train, df_test=df_val, max_epochs=40, batch_size=8, learning_rate=1e-3, model=model, save_dir=save_dir)

def classifier_training_ResNetEncoder():
    model = crnn.PretrainResnetClassifier_WithDropout
    df_train, df_val, df_test = get_subsets_classification()
    save_dir = "training/classifier/ResNetEncoder"
    # save_dir = get_name_with_timestamp(save_dir)
    train_pretrain(df_train=df_train, df_test=df_val, max_epochs=40, batch_size=8, learning_rate=1e-4, dropout_p=0.0, model=model, save_dir=save_dir)

def classifier_training_CRNN_WithDropout():
    model = crnn.PretrainCRNNClassifier
    train_pretrain(max_epochs=10, batch_size=8, learning_rate=1e-3, model=model, dropout_p=0.5, resume_dir='training_crnn_PretrainCRNNClassifier_CRNNEncoder_AdamW_20260904_235926')

def classifier_training_ResNetEncoder_WithDropout():
    model = crnn.PretrainResnetClassifier_WithDropout
    train_pretrain(dropout_p=0.5, max_epochs=15, batch_size=8, learning_rate=1e-4, model=model, resume_dir='training_crnn_PretrainResnetClassifier_WithDropout_ResNetEncoder_AdamW_20260904_025251')

# def classifier_training_ResNetEncoder_WithDropout():
#     model = crnn.PretrainResnetClassifier_WithDropout
#     train_pretrain(dropout_p=0.5, max_epochs=15, batch_size=8, learning_rate=1e-4, model=model)


# ===== Siamese Training Functions =====
def siamese_training_ResNetEncoder():
    model = crnn.PretrainResnetClassifier_WithDropout
    df_train, df_val, df_test = get_subsets_siamese()
    save_dir = "training/siamese/ResNetEncoder"
    # save_dir = get_name_with_timestamp(save_dir)
    pretrained_encoder = ResNetEncoder(embedding_dim=128, pretrained=True)
    pretrained_encoder.load_state_dict(torch.load("training/classifier/ResNetEncoder/encoder_pretrained_best.pth"))
    train_siamese(save_dir=save_dir, pretrained_encoder=pretrained_encoder, max_epochs=60, samples_per_epoch=40000, batch_size=8, learning_rate=1e-3, margin=1.0, threshold=0.5, df_train=df_train, df_test=df_test)

def siamese_training_ResNetEncoder_WithDropout():
    pretrained_encoder = crnn.ResNetEncoder(embedding_dim=128, pretrained=True, dropout_p=0.5)
    pretrained_encoder.load_state_dict(torch.load("training_crnn_PretrainResnetClassifier_WithDropout_ResNetEncoder_Adam_20260901_070459/PretrainResnetClassifier_WithDropout_encoder_pretrained.pth"))
    train_siamese(pretrained_encoder=pretrained_encoder, max_epochs=30, samples_per_epoch=20000, batch_size=8, learning_rate=1e-3, margin=1.0, threshold=0.5)
    

def siamese_training_CRNN_NoDropout():
    save_dir = "training/siamese/CRNN_NoDropout"
    df_train, df_val, df_test = get_subsets_classification()
    pretrained_encoder = crnn.CRNNEncoder(embedding_dim=128)
    pretrained_encoder.load_state_dict(torch.load("training_crnn_PretrainCRNNClassifier_CRNNEncoder_Adam_20260902_203211 copy/PretrainCRNNClassifier_encoder_pretrained.pth"))
    train_siamese(df_train=df_train, df_test=df_val, save_dir=save_dir, pretrained_encoder=pretrained_encoder, max_epochs=10, samples_per_epoch=20000, batch_size=8, learning_rate=1e-3, margin=1.0, threshold=0.5, weight_decay=0.00000)

def siamese_training_CRNN_WithDropout():
    pretrained_encoder = crnn.CRNNEncoder(embedding_dim=128)
    pretrained_encoder.load_state_dict(torch.load("training_crnn_PretrainCRNNClassifier_CRNNEncoder_AdamW_20260904_235926/PretrainCRNNClassifier_encoder_pretrained.pth"))
    train_siamese(pretrained_encoder=pretrained_encoder, max_epochs=10, samples_per_epoch=20000, batch_size=8, learning_rate=1e-3, margin=1.0, threshold=0.5, weight_decay=0.00000)

def siamese_training_CRNN_WithDropout_AdditionalDropout():
    pretrained_encoder = crnn.CRNNEncoder(embedding_dim=128)
    pretrained_encoder.load_state_dict(torch.load("training_crnn_PretrainCRNNClassifier_CRNNEncoder_AdamW_20260904_235926 copy/PretrainCRNNClassifier_encoder_pretrained.pth"))
    train_siamese(pretrained_encoder=pretrained_encoder, dropout_p=0.5, max_epochs=10, samples_per_epoch=20000, batch_size=8, learning_rate=1e-3, margin=1.0, threshold=0.5, weight_decay=0.00000)

if __name__ == "__main__":
    # ===== Classifiers =====
    classifier_training_CRNN()
    classifier_training_ResNetEncoder()
    
    # ===== Siamese =====
    # siamese_training_ResNetEncoder()
    # siamese_training_CRNN_NoDropout()
    
    
    # ===== Hyperparameters =====
    
    # ===== Binary =====
    # siamese_training_CRNN_NoDropout()
    # siamese_training_CRNN_WithDropout_AdditionalDropout()
    # classifier_training_ResNetEncoder_WithDropout()
    # classifier_training_CRNN_WithDropout()
    # classifier_training_ResNetEncoder_WithDropout()
    
    # siamese_training_ResNetEncoder_WithDropout()
    # Example usage of the imported modules
    # model = PretrainResnetClassifier
    # train_pretrain(max_epochs=30, batch_size=8, learning_rate=1e-3, model=model)

    # _, _, df_test = get_subsets_classification()    
    # # evaluate_pretrain(df_test=df_test, checkpoint_path='training/classifier/ResNetEncoder/best.pt')
    # evaluate_pretrain(df_test=df_test, checkpoint_path='training/classifier/ResNetEncoder/encoder_pretrained_best.pth')
    
    # _, _, df_test = get_subsets_siamese()
    # pretrained_encoder = ResNetEncoder(embedding_dim=128, pretrained=True)
    # pretrained_encoder.load_state_dict(torch.load("training/classifier/ResNetEncoder/encoder_pretrained_best.pth"))
    # evaluate_siamese(df_test=df_test, checkpoint_path='training/siamese/ResNetEncoder/crnn_siamese_best.pth', pretrained_encoder=pretrained_encoder)
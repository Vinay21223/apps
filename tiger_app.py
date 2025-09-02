# =====================
# 1. Imports
# =====================
import os, math
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from wildlife_datasets import datasets
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm

import streamlit as st

# Set a fixed device to avoid Streamlit re-running issues with device discovery
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# =====================
# 2. ArcFace Loss + Model (Unchanged)
# =====================
class ArcFaceLoss(nn.Module):
    def __init__(self, in_features, out_features, scale=64.0, margin=0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)

    def forward(self, input, labels):
        cosine = F.linear(F.normalize(input), F.normalize(self.weight))
        sine = torch.sqrt(1.0 - torch.clamp(cosine**2, 0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.scale

class ArcFaceNet(nn.Module):
    def __init__(self, embedding_dim=512, num_classes=100):
        super().__init__()
        self.backbone = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-224", pretrained=True, num_classes=0)
        self.embedding = nn.Linear(self.backbone.num_features, embedding_dim)
        self.arcface = ArcFaceLoss(embedding_dim, num_classes)

    def forward(self, x, labels=None):
        x = self.backbone(x)
        x = self.embedding(x)
        if labels is not None:
            return self.arcface(x, labels), x
        return x

# =====================
# 3. Dataset Handling (Slightly Modified for Caching)
# =====================
class WildlifeDataset(Dataset):
    def __init__(self, df, root, transform=None):
        self.paths = df['path'].values
        self.labels = df['identity'].astype('category').cat.codes.values
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root, self.paths[idx])).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

@st.cache_data
def load_dataset():
    datasets.ATRW.get_data('data/ATRW')
    metadata = datasets.ATRW('data/ATRW')
    st.success(f"✅ Loaded {len(metadata.df)} images, {metadata.df['identity'].nunique()} identities.")
    return metadata

@st.cache_data
def create_splits(metadata):
    df = metadata.df.copy()
    usable_ids = df['identity'].value_counts()[lambda x: x >= 2].index
    df = df[df['identity'].isin(usable_ids)]
    query_list, gallery_list = [], []
    for identity in usable_ids:
        imgs = df[df['identity'] == identity]
        q, g = train_test_split(imgs, test_size=0.5, random_state=42)
        query_list.append(q)
        gallery_list.append(g)
    return pd.concat(query_list).reset_index(drop=True), pd.concat(gallery_list).reset_index(drop=True)

# =====================
# 4. Training (Modified for Caching and Streamlit Feedback)
# =====================
@st.cache_resource
def train_model(metadata):
    st.info("🎯 Training model... This will only run once.")
    
    query_df, gallery_df = create_splits(metadata)
    train_df = pd.concat([query_df, gallery_df])

    if len(train_df) > 800:
        st.warning("Using a smaller subset for training to save memory...")
        valid_ids = train_df['identity'].value_counts()[lambda x: x >= 2].index
        train_df = train_df[train_df['identity'].isin(valid_ids)]
        train_df = train_df.groupby('identity').head(3)

    num_classes = train_df['identity'].nunique()
    st.info(f"Training with {num_classes} identities and {len(train_df)} images.")
    
    transform = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])
    train_dataset = WildlifeDataset(train_df, metadata.root, transform)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0, pin_memory=False)

    model = ArcFaceNet(embedding_dim=256, num_classes=num_classes)
    
    for param in model.backbone.parameters():
        param.requires_grad = False
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()
    model = model.to(DEVICE)
    torch.cuda.empty_cache()

    model.train()
    progress_bar = st.progress(0)
    for epoch in range(10): # num_epochs
        total_loss = 0
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE).long()
            logits, _ = model(images, labels)
            loss = criterion(logits, labels) / 2
            loss.backward()
            if (batch_idx + 1) % 2 == 0:
                optimizer.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
            total_loss += loss.item() * 2
            
            # Update Streamlit progress bar
            progress_bar.progress((epoch * len(train_loader) + batch_idx + 1) / (10 * len(train_loader)))
        st.info(f"Epoch {epoch+1} Loss: {total_loss / len(train_loader):.4f}")
        torch.cuda.empty_cache()
    
    st.success("✅ Training complete!")
    return model.cpu() # Return to CPU to save GPU memory

# =====================
# 5. Functions for Image Comparison (Modified for App)
# =====================
def get_embedding(image_path, model, transform):
    model.eval()
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0)
    img = img.to(DEVICE)
    with torch.no_grad():
        embedding = model(img).cpu().numpy()
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

def compare_two_images(image_path_1, image_path_2, model, transform, threshold=0.75):
    embed_1 = get_embedding(image_path_1, model, transform)
    embed_2 = get_embedding(image_path_2, model, transform)
    similarity = np.dot(embed_1, embed_2.T)[0][0]
    prediction = "SAME TIGER" if similarity > threshold else "DIFFERENT TIGERS"
    confidence = abs(similarity - threshold) / (1 - threshold) if similarity > threshold else abs(threshold - similarity) / threshold
    return similarity, prediction, confidence

# =====================
# 6. Main Streamlit App
# =====================
def main():
    st.set_page_config(page_title="Tiger Recognition App", layout="wide")
    st.title("🐯 Tiger Recognition System")
    st.markdown("Upload two images to see if they belong to the same tiger. The system uses a fine-tuned ArcFace model to compare their unique stripe patterns.")
    
    # Load and cache the trained model and data
    metadata = load_dataset()
    model = train_model(metadata)
    
    # User uploads and comparison
    col1, col2 = st.columns(2)
    with col1:
        uploaded_file_1 = st.file_uploader("Upload Image 1", type=["jpg", "jpeg", "png"])
    with col2:
        uploaded_file_2 = st.file_uploader("Upload Image 2", type=["jpg", "jpeg", "png"])

    if uploaded_file_1 and uploaded_file_2:
        with col1:
            st.image(uploaded_file_1, caption="Image 1", use_column_width=True)
        with col2:
            st.image(uploaded_file_2, caption="Image 2", use_column_width=True)

        # Temporary files for processing
        with open("temp_img1.jpg", "wb") as f:
            f.write(uploaded_file_1.getbuffer())
        with open("temp_img2.jpg", "wb") as f:
            f.write(uploaded_file_2.getbuffer())

        if st.button("Compare Tigers"):
            with st.spinner("Analyzing..."):
                transform = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])
                similarity, prediction, confidence = compare_two_images("temp_img1.jpg", "temp_img2.jpg", model, transform, threshold=0.5)

                st.subheader("Comparison Results:")
                st.metric(label="Similarity Score", value=f"{similarity:.4f}")
                
                if prediction == "SAME TIGER":
                    st.success(f"**Prediction**: {prediction} ✅")
                else:
                    st.error(f"**Prediction**: {prediction} ❌")
                
                st.info("The threshold for a positive match is 0.5.")
                st.write("---")

    # Display additional information
    with st.expander("Show detailed model evaluation"):
        # You'll need to adapt your plotting functions here
        st.subheader("Model Performance on Test Pairs")
        
        # This part will be slow, so you might want to cache it
        @st.cache_data
        def run_evaluation():
            with st.spinner("Generating evaluation metrics..."):
                metadata = datasets.ATRW('data/ATRW')
                query_df, gallery_df = create_splits(metadata)
                transform = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])
                y_true, y_pred, similarities = generate_confusion_matrix_data(model.to(DEVICE), metadata, query_df, gallery_df, transform, threshold=0.5, num_pairs=50, device=DEVICE)
                return y_true, y_pred, similarities

        y_true, y_pred, similarities = run_evaluation()
        
        # Plot confusion matrix and similarity distribution
        fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Different', 'Same'])
        disp.plot(cmap='Blues', ax=ax_cm, values_format='d')
        ax_cm.set_title(f'Confusion Matrix (Threshold: {0.5})\nTotal Tests: {len(y_true)}', fontsize=12)
        st.pyplot(fig_cm)
        
        fig_dist, ax_dist = plt.subplots(figsize=(10, 6))
        same_similarities = similarities[y_true == 1]
        different_similarities = similarities[y_true == 0]
        ax_dist.hist(same_similarities, bins=20, alpha=0.7, label='Same Tiger', color='green', density=True)
        ax_dist.hist(different_similarities, bins=20, alpha=0.7, label='Different Tigers', color='red', density=True)
        ax_dist.axvline(x=0.5, color='blue', linestyle='--', linewidth=3, label=f'Threshold ({0.5})')
        ax_dist.set_xlabel('Similarity Score')
        ax_dist.set_ylabel('Density')
        ax_dist.set_title('Distribution of Similarity Scores')
        ax_dist.legend()
        st.pyplot(fig_dist)

# Add your existing helper functions here
# `extract_embeddings`, `get_random_image_pair`, `generate_confusion_matrix_data`, `plot_confusion_matrix`, `plot_similarity_distribution`
# Make sure to remove any `plt.show()` calls from them and return the `fig` objects.

if __name__ == "__main__":
    main()
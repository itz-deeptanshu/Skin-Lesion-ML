import streamlit as st
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image

classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
names = ["Actinic keratosis / IEC", "Basal cell carcinoma",
         "Benign keratosis", "Dermatofibroma", "Melanoma",
         "Melanocytic nevus", "Vascular lesion"]
THRESHOLD = 0.1

@st.cache_resource
def load_model():
    m = models.efficientnet_b0()
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 7)
    m.load_state_dict(torch.load("size300.pt", map_location="cpu"))
    return m.eval()
tf = transforms.Compose([
    transforms.Resize((300, 300)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
st.title("Skin Lesion Classifier")
st.warning("Learning project only. Not for medical diagnosis.")

file = st.file_uploader("Upload a dermatoscopic image", type=["jpg", "jpeg", "png"])
if file:
    image = Image.open(file).convert("RGB")
    st.image(image, width=300)

    with torch.no_grad():
        probs = load_model()(tf(image).unsqueeze(0)).softmax(1)[0]

    mel = classes.index("mel")
    top = mel if probs[mel] >= THRESHOLD else int(probs.argmax())
    st.subheader(f"Result: {names[top]}")
    if top == mel:
        st.write("Flagged for melanoma review. False alarms are common.")

    st.bar_chart({n: float(p) for n, p in zip(names, probs)})
    st.caption("Scores are not calibrated probabilities of disease.")

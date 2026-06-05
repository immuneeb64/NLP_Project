import os
import torch
import numpy as np
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Set clean, wide page configuration
st.set_page_config(page_title="Linguistic Distress Analytics Platform", layout="centered")

# Custom CSS for a modern, minimalist card UI and professional typography
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        color: #1e293b;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .sub-heading {
        color: #64748b;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1);
        margin-bottom: 2rem;
    }
    .metric-title {
        color: #475569;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
    }
    .metric-value {
        color: #0f172a;
        font-size: 2rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .distribution-title {
        color: #1e293b;
        font-size: 1.2rem;
        font-weight: 600;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .stTextArea textarea {
        border-radius: 8px;
        border-color: #cbd5e1;
    }
    .stButton button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 500;
        border: none;
        transition: background-color 0.2s;
    }
    .stButton button:hover {
        background-color: #1d4ed8;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

class_map = {
    0: "Stress",
    1: "Depression",
    2: "Bipolar Disorder",
    3: "Personality Disorder",
    4: "Anxiety"
}

@st.cache_resource
def load_production_pipeline():
    base_model_name = "distilbert-base-uncased"
    local_weights_dir = "./mental_health_transformer"
    
    # Check if running locally with full high-resolution weights folder
    if os.path.exists(local_weights_dir) and os.path.exists(os.path.join(local_weights_dir, "model.safetensors")):
        tokenizer = AutoTokenizer.from_pretrained(local_weights_dir)
        model = AutoModelForSequenceClassification.from_pretrained(local_weights_dir)
    else:
        # Fallback to web cloud mode: Download base architecture + layer onto custom weights
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        model = AutoModelForSequenceClassification.from_pretrained(base_model_name, num_labels=5)
        
        cloud_weights_file = "custom_classifier_weights.pt"
        if os.path.exists(cloud_weights_file):
            # weights_only=False allows loading custom structural Tensor Dict keys safely
            custom_weights = torch.load(cloud_weights_file, map_location="cpu", weights_only=False)
            current_state = model.state_dict()
            current_state.update(custom_weights)
            model.load_state_dict(current_state)
            
    return tokenizer, model

tokenizer, model = load_production_pipeline()

# Header Section
st.markdown("<h1>Linguistic Distress Analytics Platform</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-heading'>Advanced natural language processing pipeline for clinical text classification and psychological metric evaluation.</p>", unsafe_allow_html=True)

if tokenizer is None or model is None:
    st.error("Pipeline initialization failed. Verify asset locations or dependency installations.")
else:
    user_post = st.text_area(
        "Input Text String for Computational Analysis:", 
        height=150,
        placeholder="Paste text sample or social media corpus post segment here..."
    )
    
    st.write("")
    if st.button("Execute Pipeline Analysis"):
        if user_post.strip() == "":
            st.warning("Analysis failed. Please provide a valid textual sequence.")
        else:
            with st.spinner("Processing self-attention weights and mapping vector probabilities..."):
                # Run text through vocabulary tokenization mappings
                inputs = tokenizer(
                    user_post, 
                    truncation=True, 
                    padding="max_length", 
                    max_length=128, 
                    return_tensors="pt"
                )
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1).numpy()[0]
                    
                predicted_class_id = np.argmax(probabilities)
                predicted_label = class_map[predicted_class_id]
                confidence_score = probabilities[predicted_class_id] * 100
                
                # Render Clean UI Primary Prediction Metric Card
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-title">Primary Predicted Classification</div>
                        <div class="metric-value">{predicted_label}</div>
                        <div style="margin-top: 1rem; color: #64748b; font-size: 0.9rem;">
                            Pipeline Confidence Level: <strong>{confidence_score:.2f}%</strong>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Granular Probabilities Vector Bars
                st.markdown("<div class='distribution-title'>Probability Distribution Vectors</div>", unsafe_allow_html=True)
                
                for idx, label_name in class_map.items():
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        st.write(f"**{label_name}**")
                    with col2:
                        st.progress(float(probabilities[idx]))
                        st.caption(f"Density: {probabilities[idx] * 100:.1f}%")
import os
import torch
from safetensors.torch import load_file

# Load the weights you trained locally
local_model_path = "./mental_health_transformer"
safetensors_file = os.path.join(local_model_path, "model.safetensors")

if os.path.exists(safetensors_file):
    # Use safetensors native loader instead of torch.load
    state_dict = load_file(safetensors_file, device="cpu")
    
    # Extract only the custom classification head weights
    classifier_weights = {
        k: v for k, v in state_dict.items() if "classifier" in k or "pre_classifier" in k
    }
    
    # Save this tiny file (under 5MB) directly into your project directory
    # We can use standard torch.save here since we are writing a native PyTorch tensor dictionary
    torch.save(classifier_weights, "custom_classifier_weights.pt")
    print("Success! Custom classification head exported to custom_classifier_weights.pt")
else:
    print(f"Error: Could not find {safetensors_file}")
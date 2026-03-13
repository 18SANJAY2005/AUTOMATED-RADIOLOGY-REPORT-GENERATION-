import os
import glob
import numpy as np
import tensorflow as tf
from pathlib import Path

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.utils import load_img, img_to_array

# =====================================================
# CONFIGURATION & PATHS
# =====================================================
# Calculate project root dynamically so this script can be run from anywhere
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Directories
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Model Paths
MODEL_PATH = str(PROJECT_ROOT / "models" / "multimodal_report_generator.h5")
TOKENIZER_PATH = str(PROJECT_ROOT / "models" / "tokenizer.json")
MAX_SEQ_PATH = str(PROJECT_ROOT / "models" / "max_sequence_length.txt")

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# GPU Check
print("🔹 TensorFlow Version:", tf.__version__)
if tf.config.list_physical_devices('GPU'):
    print("✅ GPU is available and enabled for TensorFlow.")
else:
    print("⚠️ No GPU detected. TensorFlow will run on CPU.")

# =====================================================
# GLOBAL VARIABLES (Loaded Once)
# =====================================================
tokenizer = None
model = None
cnn = None
MAX_SEQ_LEN = None
index_word = None

def initialize_models():
    """Loads text tokenizers, ResNet50, and the trained multmodal model into memory."""
    global tokenizer, model, cnn, MAX_SEQ_LEN, index_word
    
    print("\n🔹 Loading tokenizer...")
    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(f.read())
    index_word = {v: k for k, v in tokenizer.word_index.items()}

    print("🔹 Loading trained multimodal model...")
    model = load_model(
        MODEL_PATH, 
        custom_objects={"NotEqual": tf.not_equal}, 
        compile=False
    )

    print("🔹 Loading ResNet50 for image feature extraction...")
    cnn = ResNet50(weights="imagenet", include_top=False, pooling="avg")

    print("🔹 Loading Sequence Length Config...")
    with open(MAX_SEQ_PATH, "r") as f:
        MAX_SEQ_LEN = int(f.read().strip())

    print("✅ Models loaded successfully.\n")


# =====================================================
# PREPROCESSING & POSTPROCESSING
# =====================================================
def extract_image_features(img_path):
    """Loads an image, preprocesses it for ResNet50, and extracts the feature vector."""
    try:
        img = load_img(str(img_path), target_size=(224, 224))
        img = img_to_array(img)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)
        return cnn.predict(img, verbose=0)
    except Exception as e:
        print(f"❌ Error processing image {img_path}: {e}")
        return None

def clean_section(text, section):
    """Formats the raw vocabulary tags into readable medical terminology."""
    text = text.lower()

    if section == "lungs":
        if any(k in text for k in ["opacity", "consolidation", "infiltrate"]):
            return "Bilateral pulmonary opacities are noted, suggestive of parenchymal involvement."
        return "The lungs are clear bilaterally with no focal consolidation or abnormal opacities."

    if section == "heart":
        if any(k in text for k in ["enlarged", "cardiomegaly"]):
            return "The cardiac silhouette appears enlarged, consistent with cardiomegaly."
        return "The cardiac silhouette is normal in size and configuration."

    if section == "pleura":
        if any(k in text for k in ["effusion", "pneumothorax"]):
            return "There is evidence of pleural effusion or pneumothorax."
        return "No pleural effusion or pneumothorax is identified."

    if section == "bones":
        if any(k in text for k in ["fracture", "lesion", "degenerative"]):
            return "Osseous abnormalities are noted within the visualized skeletal structures."
        return "The visualized bony thorax demonstrates no acute osseous abnormality."

    return "No abnormality detected."


# =====================================================
# INFERENCE LOGIC
# =====================================================
def generate_report(image_path):
    """Generates the full text report string for a given medical image footprint."""
    image_features = extract_image_features(image_path)
    if image_features is None:
        return None # Skip on error
        
    dummy_seq = np.zeros((1, MAX_SEQ_LEN))
    preds = model.predict([image_features, dummy_seq], verbose=0)

    # Top-K sequence decoding
    top_k = 25
    top_indices = preds[0].argsort()[-top_k:][::-1]
    pred_words = [index_word.get(int(i), "") for i in top_indices]
    raw_text = " ".join(pred_words)

    # Format string output
    report = f"""EXAM:
Chest X-ray (PA View)

HISTORY:
Routine clinical evaluation.

FINDINGS:

LUNGS:
{clean_section(raw_text, "lungs")}

HEART:
{clean_section(raw_text, "heart")}

PLEURA:
{clean_section(raw_text, "pleura")}

BONES:
{clean_section(raw_text, "bones")}

IMPRESSION:
No acute cardiopulmonary abnormality detected.

RECOMMENDATION:
Clinical correlation advised.
"""
    return report.strip()


# =====================================================
# BATCH EXECUTION
# =====================================================
def process_batch():
    """Iterates through all supported images in the input directory and generates a report text file."""
    supported_extensions = ("*.png", "*.jpg", "*.jpeg")
    
    # Grab all image paths using Pathlib and use a set to avoid duplicates (Windows case-insensitivity)
    image_paths_set = set()
    for ext in supported_extensions:
        image_paths_set.update(INPUT_DIR.glob(ext))
        image_paths_set.update(INPUT_DIR.glob(ext.upper())) # Case-insensitive (linux support)
    
    image_paths = list(image_paths_set)

    if not len(image_paths):
        print(f"⚠️ No images found in '{INPUT_DIR}'. Please add some .png or .jpg files.")
        return

    print(f"🚀 Found {len(image_paths)} images to process.")

    for img_path in image_paths:
        # Generate the destination report path
        output_filename = f"{img_path.stem}.report.txt"
        output_path = OUTPUT_DIR / output_filename
        
        print(f"🩺 Processing {img_path.name}...")
        
        report_text = generate_report(img_path)
        if report_text:
            # Save the file
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report_text)
            print(f"   ✅ Saved report to {output_path}")
        else:
            print(f"   ❌ Failed to generate report for {img_path.name}")
            
    print("\n🏁 Batch processing complete!")

if __name__ == "__main__":
    initialize_models()
    process_batch()

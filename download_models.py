"""
Download lightweight OpenCV DNN models for face detection and gender classification.
These are Caffe-based models, much smaller than DeepFace (~55MB total vs 537MB).
"""

import os
import sys

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

# Use gdown for Google Drive downloads (reliable for large model files)
# and urllib for small files
SMALL_MODELS = {
    "face_deploy.prototxt": 
        "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "face_net.caffemodel": 
        "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
    "gender_deploy.prototxt": 
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/gender_deploy.prototxt",
    "age_deploy.prototxt": 
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt",
}

# Large caffemodel files from Google Drive (reliable hosting)
GDRIVE_MODELS = {
    "gender_net.caffemodel": "https://drive.google.com/uc?id=1W_moLzMlGiELyPxWiYQJ9KFaXroQ_pfC",
    "age_net.caffemodel": "https://drive.google.com/uc?id=1kiusFljZc9QfcIYdU2s7xrtWHTraHwmW",
}

def download_small_models():
    """Download small models using urllib."""
    import urllib.request
    
    for filename, url in SMALL_MODELS.items():
        filepath = os.path.join(MODELS_DIR, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 100:
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"  [OK] {filename} already exists ({size_mb:.1f} MB)")
            continue
        
        print(f"  Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"  [OK] {filename} ({size_mb:.1f} MB)")
        except Exception as e:
            print(f"  [ERROR] {filename}: {e}")
            if os.path.exists(filepath):
                os.remove(filepath)
            return False
    return True

def download_gdrive_models():
    """Download large caffemodel files from Google Drive using gdown."""
    try:
        import gdown
    except ImportError:
        print("  [ERROR] gdown not installed. Run: pip install gdown")
        return False
    
    for filename, url in GDRIVE_MODELS.items():
        filepath = os.path.join(MODELS_DIR, filename)
        if os.path.exists(filepath) and os.path.getsize(filepath) > 1_000_000:
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"  [OK] {filename} already exists ({size_mb:.1f} MB)")
            continue
        
        print(f"  Downloading {filename} from Google Drive...")
        try:
            gdown.download(url, filepath, quiet=False)
            if os.path.exists(filepath) and os.path.getsize(filepath) > 1_000_000:
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                print(f"  [OK] {filename} ({size_mb:.1f} MB)")
            else:
                print(f"  [ERROR] {filename} download failed or file too small")
                if os.path.exists(filepath):
                    os.remove(filepath)
                return False
        except Exception as e:
            print(f"  [ERROR] {filename}: {e}")
            if os.path.exists(filepath):
                os.remove(filepath)
            return False
    return True

def download_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("Step 1: Downloading small model files...")
    if not download_small_models():
        sys.exit(1)
    
    print("\nStep 2: Downloading large caffemodel files from Google Drive...")
    if not download_gdrive_models():
        sys.exit(1)
    
    print("\n✅ All models downloaded successfully!")
    print(f"   Models directory: {MODELS_DIR}")

if __name__ == "__main__":
    print("=" * 50)
    print("  Downloading OpenCV DNN Models")
    print("=" * 50 + "\n")
    download_models()

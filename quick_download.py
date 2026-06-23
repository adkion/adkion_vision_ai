"""Quick download of gender_net.caffemodel from alternative GitHub source."""
import urllib.request
import os

models_dir = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(models_dir, exist_ok=True)

urls = {
    "gender_net.caffemodel": "https://github.com/rajveersinghcse/Age-and-Gender-Detection-System/raw/main/constants/gender_net.caffemodel",
    "age_net.caffemodel": "https://github.com/rajveersinghcse/Age-and-Gender-Detection-System/raw/main/constants/age_net.caffemodel",
}

for filename, url in urls.items():
    filepath = os.path.join(models_dir, filename)
    if os.path.exists(filepath) and os.path.getsize(filepath) > 1_000_000:
        print(f"[OK] {filename} already exists ({os.path.getsize(filepath)/1024/1024:.1f} MB)")
        continue
    print(f"Downloading {filename}...")
    try:
        urllib.request.urlretrieve(url, filepath)
        size = os.path.getsize(filepath)
        print(f"[OK] {filename} ({size/1024/1024:.1f} MB)")
    except Exception as e:
        print(f"[ERROR] {e}")
        # Try alternative URL
        alt_url = url.replace("rajveersinghcse/Age-and-Gender-Detection-System/raw/main/constants", 
                              "21072002/Gender-and-Age-Detection-with-OpenCV-and-Deep-Learning/raw/main")
        print(f"Trying alternative URL...")
        try:
            urllib.request.urlretrieve(alt_url, filepath)
            size = os.path.getsize(filepath)
            print(f"[OK] {filename} ({size/1024/1024:.1f} MB)")
        except Exception as e2:
            print(f"[ERROR] Alternative also failed: {e2}")

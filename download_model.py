from huggingface_hub import hf_hub_download
import os

print("Downloading pretrained GTSRB model...")
path = hf_hub_download(
    repo_id="christiansafka/img_classify_gtsrb",
    filename="gtsrb_resnet18.pth",
    local_dir="."
)
print(f"Downloaded to: {path}")
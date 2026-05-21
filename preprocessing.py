import os
import cv2
import random
import matplotlib.pyplot as plt

# Dataset path (based on your folder structure)
BASE_DIR = "archive/chest_xray"
TRAIN_DIR = os.path.join(BASE_DIR, "train")

CATEGORIES = ["NORMAL", "PNEUMONIA"]

def show_sample_images(num_images=6):
    plt.figure(figsize=(12, 6))

    for i in range(num_images):
        category = random.choice(CATEGORIES)
        folder_path = os.path.join(TRAIN_DIR, category)

        img_name = random.choice(os.listdir(folder_path))
        img_path = os.path.join(folder_path, img_name)

        # Read image in grayscale
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        plt.subplot(2, 3, i + 1)
        plt.imshow(img, cmap='gray')
        plt.title(category)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    show_sample_images()

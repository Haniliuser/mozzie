import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
from utils.image_util import *

import random
import cv2

EXPERIMENT_FOLDER = "data/experiments/01uninfmoswell"
IMAGE_FOLDER = f"{EXPERIMENT_FOLDER}/raw_images"
DEST_FOLDER = f"{EXPERIMENT_FOLDER}/cropped_images"
N_IMAGES = 8

cropper = Cropper(f"{EXPERIMENT_FOLDER}/labels.csv")

def select_images(n: int) -> list[str]:
    """Select n random images from the IMAGE_FOLDER

    Args:
        n (int): The number of images to select

    Returns:
        list[str]: A list of the paths of the selected images
    """

    images = os.listdir(IMAGE_FOLDER)
    return random.sample(images, n)


#crop and save the images
def crop_and_save(imgs: list[str]):
    """Crop the images and save them to the cropped_images folder

    Args:
        imgs (list[str]): A list of image paths
    """
    for i, img in enumerate(imgs):
        img_path = f"{IMAGE_FOLDER}/{img}"
        image = cv2.imread(img_path)
        for j in range(len(cropper.points)):
            cropped = cropper.crop(image, j)
            cv2.imwrite(f"{DEST_FOLDER}/{i}_{j}.jpg", cropped)


if __name__ == "__main__":
    images = select_images(N_IMAGES)
    print(images)
    crop_and_save(images)

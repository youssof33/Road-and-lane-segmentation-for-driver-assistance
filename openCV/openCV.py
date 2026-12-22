
import cv2
import numpy as np
import os

# 1. Define input and output folders
input_folder = r"C:\Users\maya\laneProject\Road-and-lane-segmentation-for-driver-assistance\openCV\pic"

output_folder = r"C:\Users\maya\laneProject\Road-and-lane-segmentation-for-driver-assistance\openCV\output"

# 2. Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# 3. Define supported image formats
image_extensions = (".jpg", ".jpeg", ".png", ".bmp")

# 4. Define HSV color ranges

# White lane markings
white_lower = np.array([0, 0, 180])
white_upper = np.array([180, 50, 255])

# Yellow lane markings
yellow_lower = np.array([15, 70, 70])
yellow_upper = np.array([40, 255, 255])

# 5. Loop through all images in the input folder
for filename in os.listdir(input_folder):

    if filename.lower().endswith(image_extensions):

        # Read image
        image_path = os.path.join(input_folder, filename)
        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not read: {filename}")
            continue

        print(f"Processing: {filename}")

        # 6. Convert BGR to HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 7. Create white and yellow masks
        white_mask = cv2.inRange(
            hsv, white_lower, white_upper
        )

        yellow_mask = cv2.inRange(
            hsv, yellow_lower, yellow_upper
        )

        # 8. Combine masks
        combined_mask = cv2.bitwise_or(
            white_mask, yellow_mask
        )

        # 9. Create black background
        result = np.zeros_like(image)

        # 10. Color detected lanes
        result[white_mask > 0] = [255, 255, 255]
        result[yellow_mask > 0] = [0, 255, 255]

        # 11. Create a separate folder for this image
        image_name = os.path.splitext(filename)[0]

        image_output_folder = os.path.join(
            output_folder, image_name
        )

        os.makedirs(image_output_folder, exist_ok=True)

        # 12. Save all results
        cv2.imwrite(
            os.path.join(image_output_folder, "original.jpg"),
            image
        )

        cv2.imwrite(
            os.path.join(image_output_folder, "white_mask.jpg"),
            white_mask
        )

        cv2.imwrite(
            os.path.join(image_output_folder, "yellow_mask.jpg"),
            yellow_mask
        )

        cv2.imwrite(
            os.path.join(image_output_folder, "combined_mask.jpg"),
            combined_mask
        )

        cv2.imwrite(
            os.path.join(image_output_folder, "final_segmentation.jpg"),
            result
        )

        print(f"Saved results in: {image_output_folder}")

print("\nAll images processed successfully!")

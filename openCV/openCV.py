
import cv2
import numpy as np

# 1. Read the original image
image = cv2.imread(
    r"C:\Users\maya\laneProject\Road-and-lane-segmentation-for-driver-assistance\openCV\pic\cabc30fc-eb673c5a.jpg"
)

if image is None:
    print("Error: Could not load image!")
    exit()

# 2. Convert image from BGR to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 3. Define the color ranges

# White lane markings
white_lower = np.array([0, 0, 180])
white_upper = np.array([180, 50, 255])

# Yellow lane markings
yellow_lower = np.array([15, 70, 70])
yellow_upper = np.array([40, 255, 255])

# 4. Create masks
white_mask = cv2.inRange(hsv, white_lower, white_upper)
yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)

# 5. Combine both masks
combined_mask = cv2.bitwise_or(white_mask, yellow_mask)

# 6. Create a completely black image
result = np.zeros_like(image)

# 7. Color the detected lanes
result[white_mask > 0] = [255, 255, 255]  # White
result[yellow_mask > 0] = [0, 255, 255]  # Yellow

# 8. Display results
cv2.imshow("Original Image", image)
cv2.imshow("White Mask", white_mask)
cv2.imshow("Yellow Mask", yellow_mask)
cv2.imshow("Combined Mask", combined_mask)
cv2.imshow("Final Lane Segmentation", result)

cv2.waitKey(0)
cv2.destroyAllWindows()

# 9. Save the result
cv2.imwrite(
    r"C:\Users\maya\laneProject\Road-and-lane-segmentation-for-driver-assistance\openCV\output\lane_segmentation_result.jpg",
    result
)

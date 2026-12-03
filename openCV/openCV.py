import cv2

image = cv2.imread(
    r"C:\Users\maya\laneProject\Road-and-lane-segmentation-for-driver-assistance\openCV\pic\cabc30fc-eb673c5a.jpg"
)

if image is None:
    print("Error: Image not found!")
else:
    print("Image loaded successfully!")

    cv2.imshow("Original Road Image", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
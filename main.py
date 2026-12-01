# import cv2
# import numpy as np

# # img = cv2.imread("D:\Computer_Vision\pexels-photo-10615070.webp")#reads an image
# # gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# # resized = cv2.resize(img, (400, 300))

# # cv2.imshow("Resized image", resized)
# # cv2.imshow("My image", img)
# # # cv2.imshow("Grayscle", gray)

# # cv2.waitKey(0)
# # cv2.destroyAllWindows()



 
# img = np.zeros((400, 300, 3))

# #Drawing Rectangle
# cv2.rectangle()

import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Live show", frame) 
    if cv2.waitKey(1) & 0xff == ord('q'):
        break
cap.release()
cv2.destroyAllWindows() 
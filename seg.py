import numpy as np
import cv2
import logging

# Configure logging
logger = logging.getLogger(__name__)

def find_contours(dimensions, img):
    contours, _ = cv2.findContours(img.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    lower_width = dimensions[0]
    upper_width = dimensions[1]
    lower_height = dimensions[2]
    upper_height = dimensions[3]

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    ii = img.copy()

    x_cntr_list = []
    target_contours = []
    img_res = []

    for cntr in contours:
        intX, intY, intWidth, intHeight = cv2.boundingRect(cntr)

        if (
            intWidth > lower_width
            and intWidth < upper_width
            and intHeight > lower_height
            and intHeight < upper_height
        ):
            x_cntr_list.append(intX)

            char = img[intY:intY + intHeight, intX:intX + intWidth]
            char = cv2.resize(char, (20, 40))

            cv2.rectangle(
                ii, (intX, intY), (intWidth + intX, intY + intHeight), (50, 21, 200), 2
            )

            char = cv2.subtract(255, char)

            char_copy = np.zeros((44, 24))
            char_copy[2:42, 2:22] = char
            char_copy[0:2, :] = 0
            char_copy[:, 0:2] = 0
            char_copy[42:44, :] = 0
            char_copy[:, 22:24] = 0

            img_res.append(char_copy) 

    # Note: matplotlib visualization removed for production use
    # Character detection visualization would be available in 'ii' variable
    
    indices = sorted(range(len(x_cntr_list)), key=lambda k: x_cntr_list[k])
    img_res_copy = []

    for idx in indices:
        img_res_copy.append(img_res[idx]) 
    img_res = np.array(img_res_copy)

    return img_res

def segment_characters(image):
    img_lp = cv2.resize(image, (333, 75))
    img_gray_lp = cv2.cvtColor(img_lp, cv2.COLOR_BGR2GRAY)
    _, img_binary_lp = cv2.threshold(
        img_gray_lp, 200, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    img_binary_lp = cv2.erode(img_binary_lp, (3, 3))
    img_binary_lp = cv2.dilate(img_binary_lp, (3, 3))

    LP_WIDTH = img_binary_lp.shape[0]
    LP_HEIGHT = img_binary_lp.shape[1]

    img_binary_lp[0:3, :] = 255
    img_binary_lp[:, 0:3] = 255
    img_binary_lp[72:75, :] = 255
    img_binary_lp[:, 330:333] = 255

    dimensions = [
        LP_WIDTH / 6,
        LP_WIDTH / 2,
        LP_HEIGHT / 10,
        2 * LP_HEIGHT / 3
    ]
    
    # Note: matplotlib visualization and file writing removed for production use
    # Processed binary image available in 'img_binary_lp' variable
    
    try:
        char_list = find_contours(dimensions, img_binary_lp)
        logger.info(f"Segmented {len(char_list)} characters from license plate")
        return char_list
    except Exception as e:
        logger.error(f"Error in character segmentation: {e}")
        return []

# img = cv2.imread("./static/roi/roi_1506_832_1328_249.jpg")
# char = segment_characters(img)

# for i in range(len(char)):
#     plt.subplot(1, len(char), i + 1)
#     plt.imshow(char[i], cmap="gray")
#     plt.axis("on")
#     plt.title("Char {}".format(i + 1))
#     plt.gca().set_xticks([])
#     plt.gca().set_yticks([])

# plt.show()

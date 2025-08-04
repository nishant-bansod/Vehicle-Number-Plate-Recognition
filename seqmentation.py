"""
Character segmentation module for license plates.
This module provides functions to segment individual characters from license plate images.
"""

import matplotlib.pyplot as plt
import numpy as np
import cv2

def find_contours(dimensions, img):
    """
    Find and filter contours based on character dimensions.
    
    Args:
        dimensions (list): [lower_width, upper_width, lower_height, upper_height]
        img (numpy.ndarray): Binary image
        
    Returns:
        numpy.ndarray: Array of segmented character images
    """
    # Find all contours in the image
    contours, _ = cv2.findContours(img.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Retrieve potential dimensions
    lower_width = dimensions[0]
    upper_width = dimensions[1]
    lower_height = dimensions[2]
    upper_height = dimensions[3]

    # Check largest 15 contours for characters
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    ii = img.copy()

    x_cntr_list = []
    img_res = []

    for cntr in contours:
        # Detect contour in binary image and returns the coordinates of the rectangle enclosing it
        intX, intY, intWidth, intHeight = cv2.boundingRect(cntr)

        # Check the dimensions of the contour to filter out the characters by contour's size
        if (
            intWidth > lower_width
            and intWidth < upper_width
            and intHeight > lower_height
            and intHeight < upper_height
        ):
            x_cntr_list.append(intX)  # Store the x-coordinate of the character's contour

            # Extract each character using the enclosing rectangle's coordinates
            char = img[intY:intY + intHeight, intX:intX + intWidth]
            char = cv2.resize(char, (20, 40))

            cv2.rectangle(
                ii, (intX, intY), (intWidth + intX, intY + intHeight), (50, 21, 200), 2
            )

            # Format result for classification: invert colors
            char = cv2.subtract(255, char)

            # Resize the image to 24x44 with a black border
            char_copy = np.zeros((44, 24))
            char_copy[2:42, 2:22] = char
            char_copy[0:2, :] = 0
            char_copy[:, 0:2] = 0
            char_copy[42:44, :] = 0
            char_copy[:, 22:24] = 0

            img_res.append(char_copy)  # List that stores the character's binary image

    # Return characters in ascending order with respect to the x-coordinate (left-most character first)
    # Note: plt.show() removed for production use - would cause issues on headless servers
    
    # Sort character indices by x-coordinate
    indices = sorted(range(len(x_cntr_list)), key=lambda k: x_cntr_list[k])
    img_res_copy = []

    for idx in indices:
        img_res_copy.append(img_res[idx])  # Store character images according to their index
    img_res = np.array(img_res_copy)

    return img_res

def segment_characters(image):
    """
    Segment characters from a license plate image.
    
    Args:
        image (numpy.ndarray): Input license plate image
        
    Returns:
        numpy.ndarray: Array of segmented character images
    """
    # Preprocess cropped license plate image
    img_lp = cv2.resize(image, (333, 75))
    img_gray_lp = cv2.cvtColor(img_lp, cv2.COLOR_BGR2GRAY)
    _, img_binary_lp = cv2.threshold(
        img_gray_lp, 200, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    img_binary_lp = cv2.erode(img_binary_lp, (3, 3))
    img_binary_lp = cv2.dilate(img_binary_lp, (3, 3))

    LP_WIDTH = img_binary_lp.shape[0]
    LP_HEIGHT = img_binary_lp.shape[1]

    # Make borders white
    img_binary_lp[0:3, :] = 255
    img_binary_lp[:, 0:3] = 255
    img_binary_lp[72:75, :] = 255
    img_binary_lp[:, 330:333] = 255

    # Estimations of character contour sizes of cropped license plates
    dimensions = [
        LP_WIDTH / 6,
        LP_WIDTH / 2,
        LP_HEIGHT / 10,
        2 * LP_HEIGHT / 3
    ]
    
    # Note: plt.show() and cv2.imwrite() removed for production use
    # They would cause issues in production environment

    # Get contours within cropped license plate
    char_list = find_contours(dimensions, img_binary_lp)

    return char_list

# Example usage (commented out for production)
# if __name__ == "__main__":
#     img = cv2.imread("roi_71_58_78_38.jpg")
#     if img is not None:
#         char = segment_characters(img)
#         print(f"Segmented {len(char)} characters")
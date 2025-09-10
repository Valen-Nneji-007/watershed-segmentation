import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import os

def watershed():
    #root = os.getcwd()
    #imgPath = os.path.join('demoImages//tesla.jpg')
    resize = cv.imread("C:/Users/Administrator/Documents/vs_code/computer_vision/opencv_intro/opencv_intro/opencv_intro/me.jpg")

    img = cv.resize(resize,(342,512))
    #img = cv.imread(imgPath)
    img = img[900:1300,300:900]

    imgRGB = cv.cvtColor(img,cv.COLOR_BGR2RGB)
    img = cv.cvtColor(img,cv.COLOR_BGR2GRAY)

    plt.figure()
    plt.subplot(231)
    plt.imshow(img,cmap='gray')

    plt.subplot(232)
    _,imgThreshold = cv.threshold(img,120, 255, cv.THRESH_BINARY_INV)
    plt.imshow(imgThreshold,cmap='gray')

    plt.sunplot(233)
    kernel = np.ones((3,3),np.uint8)
    imgDilate = cv.morphologyEx(imgThreshold, cv.MORPH_DILATE, kernel)
    plt.imshow(imgDilate)

    plt.subplot(234)
    disTrans = cv.distanceTransform(imgDilate, cv.DIST_L2, 5)
    plt.show(disTrans)



    plt.show()




if __name__ == '__main__':
    watershed()
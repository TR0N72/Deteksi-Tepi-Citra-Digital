import cv2
import numpy as np
import matplotlib.pyplot as plt

def main():
    img_size = 200
    image = np.zeros((img_size, img_size), dtype=np.uint8)
    image[50:150, 50:150] = 255
    
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)

    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    
    abs_sobelx = cv2.convertScaleAbs(sobelx)
    abs_sobely = cv2.convertScaleAbs(sobely)
    abs_magnitude = cv2.convertScaleAbs(gradient_magnitude)

    titles = ['Original Image', 'Gradient X (Turunan thdp X)', 'Gradient Y (Turunan thdp Y)', 'Edge Magnitude (Hasil Deteksi)']
    images = [image, abs_sobelx, abs_sobely, abs_magnitude]

    plt.figure(figsize=(10, 8))
    for i in range(4):
        plt.subplot(2, 2, i+1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

    print("Demonstration complete. The visualization shows how derivatives identify edges.")

if __name__ == "__main__":
    main()

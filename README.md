# CNN-chest-CTscan-classifier
This project aims to build a Convolution Neural Network taking chest CT-scan images as input from patient records to determine whether the patient has any symptoms of common lung cancers and what type of lung cancer the patient might have. 

## Dataset
The chest CT-scan image dataset used for CNN training and testing is from Kaggle (https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images/data). Images are divided into train data (70%), test data(20%), and validation data(10%), each including 4 subfolders separating normal chest CT-scan images and abnormal chest CT-scan images. For abnormal chest CT-scan images, this data set includes CT-scan images under 3 distinct lung cancers: adenocarcinoma, large cell carcinoma, and squamous cell carcinoma.

The table below summarizes how many images, or input data, each category has. 

|  | Normal | Adenocarcinoma| Large Cell Carcinoma | Squamous Cell Carcinoma | Total |
| -------- | -------- | -------- | -------- | -------- | -------- |
| Train | 148 | 195 | 115 | 155 | 613 |
| Test | 54 | 120 | 51 | 90 | 315 |
| Valid | 23 | 23 | 21 | 15 | 82 |
| Total | 225 | 338 | 187 | 260 | 1010 |


## Comments of Mathematical Use in the Project
This project builds a convolution neural network (CNN) that serves as a classifier which decides whether the given CT-scan image belongs to a person with diseases and if the scan shows abnormalities, the CNN also determines which subcategory of lung cancer this patient has. 
A CNN is a type of deep learning neural network composed of layers, or functional units, each incorporated with 3 features: convolution, nonlinear activation function, and pooling. The input data for CNN are images. Before passing down to CNN, every input image is discretized from a 2D image to a m by m matrix M. Then, inside CNN, convolution takes place to calculate the weighted sum and find the feature map. In convolution, we define a multidimensional vector called kernel as a k by k matrix (K)  (we defined the size but k < the size of M). The kernel serves as the filter to detect and preserve the useful information in the original image. For every submatrix m in M that is k by k, we multiply every element in m to its corresponding element in K. After all elements in m and K have been multiplied, we sum up the product of each pair of corresponding elements in m and K and summarize all the weighted sum as an output matrix called feature map. The feature map is passed down to a non-linear activation function ReLU to remove potential negative values in the cells in terms of the prevention of vanishing gradients. Then, a max pooling function that reports the maximum value among a rectangular neighborhood takes the processed feature maps as inputs and outputs the maximized feature matrix. This step serves as denoising and dimension reduction.

## Timeline

| Time | Objectives|
| :-------- | :-------- |
| 11/22-11/28 | <ul><li>Schedule a meeting with Luca to check</li><li>Look for tutorials of building CNN</li></ul> |
| 11/29-12/5 | <ul><li>Draft the pseudocode of CNN</li><li>Program CNN</li><li>The program should be tested at least once by the end of this week</li></ul>
| 12/6-12/12 | <ul><li>If the program is not finalized, finalize the program</li><li>Analyze the result</li><li>Start to work on the slide deck</li></ul> |
| 12/13-12/19 | <ul><li>Finalize the slides</li><li>Prepare for the recorded video</li></ul>|
| 12/20-12/22 | <ul><li>Record the video</li><li>Submit the video and final slide deck on Moodle</li></ul> |


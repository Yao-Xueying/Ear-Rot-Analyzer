Ear Rot Analyzer
First, you need to download the packaged Ear Rot Analyzer software, the accompanying ONNX model, and the test dataset (demo_data). These can be obtained through the following link:

Download Link: https://pan.quark.cn/s/3e2c85e98d3d

After extracting the files, double-click to run the main program. The interface is divided into three sections: the left side for data management (supporting single or batch processing), the top right for image visualization (displaying RGB, Cropped, Mask, and Overlay results), and the bottom right table for quantitative analysis data.

Prepare Hyperspectral Data:

Capture hyperspectral images of the entire surface of the corn ear. Ensure your data includes the corresponding .hdr files. The software features a built-in ORB-RANSAC algorithm for automatic orientation recognition and redundancy-free cropping. No manual cropping is required. A demo_data folder is provided in the download link for testing. The analysis progress is displayed at the bottom left of the interface.

Data Import and Analysis:

After selecting the required hyperspectral files, click Start Analysis to view the results and images. The specific steps are as follows:

Add single data: Click the Add Data button on the left to select the hyperspectral file (.hdr) you want to analyze.

Batch add folder: Click the Add Folder button to select a directory containing multiple datasets. The software will automatically retrieve all files and add them to the File Queue.

Start analysis: Select a file from the queue and click the Start Analysis button. The software handles automatic cropping and lesion area extraction in the background.

View results: Once the analysis is complete, the main window displays the four-stage results: Original Image (RGB), Cropped Image, Segmentation Mask, and Overlay Preview.

Exporting Quantitative Results:

Six disease-related metrics are automatically displayed in the table at the bottom right after analysis.

1. Export data: Click the Export Data (.csv) button above the table to save all calculation results into a standard table for statistical analysis.

2. Clear queue: Click the Clear Queue button on the left to reset the current list and results for a new batch of data.

Open Source and Code Description:

All source code for this project is publicly available for validation and further research:

main.py: Contains the complete GUI logic and overall workflow control.

Model_CNNLSTM_Epoch100.onnx: The core CNN-Bi-LSTM model for inference, driven by the lightweight ONNX Runtime.
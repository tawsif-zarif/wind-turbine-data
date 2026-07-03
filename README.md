# Wind Turbine Data Visualisation

## Overview
This repository contains a Python-based workflow for processing, filtering, and visualising wind turbine telemetry. The core logic is designed to ingest raw operational data, clean the signal to remove noise, and generate analytical plots that provide insights into the turbine's performance and physical dynamics.

## Repository Contents

*   **`T1.csv`**: The raw dataset containing the time-series telemetry from the wind turbine. 
*   **`Data Filtering 2.ipynb`**: The primary Jupyter Notebook. This file contains the complete data pipeline and visualization logic.

## What the Code Does

The `Data Filtering 2.ipynb` notebook is structured into three main analytical phases:

1.  **Data Ingestion and Preprocessing**: The code begins by reading the raw time-series data from `T1.csv`, typically using a library like `pandas`. It handles initial data formatting, such as structuring arrays, handling missing values, and ensuring the telemetry variables (e.g., wind speed, power output, rotor RPM) are correctly formatted for numerical analysis.

2.  **Signal Filtering and Computation**: Raw sensor data often contains high-frequency noise or anomalous spikes. The notebook applies numerical filtering techniques using `numpy` to smooth the dataset. This step isolates the core operational trends from transient sensor noise, preparing the data for accurate engineering analysis.

3.  **Data Visualisation**: Utilizing `matplotlib` or similar plotting tools, the notebook generates several key visualisations. These plots represent the filtered data visually, allowing for immediate analysis of operational variables over time. This might include time-series graphs or scatter plots representing power generation against wind speed, which are critical for evaluating the efficiency and state of the turbine system.

## How to Run

1.  Ensure you have a standard scientific Python environment installed, including Python 3.x, Jupyter Notebook, `pandas`, `numpy`, and `matplotlib`.
2.  Clone this repository to your local machine.
3.  Ensure that `T1.csv` and `Data Filtering 2.ipynb` are located in the same root directory.
4.  Launch Jupyter Notebook from your terminal, open `Data Filtering 2.ipynb`, and execute the cells sequentially to run the filtering algorithms and render the visualisations.

## Author
*   Tawsif

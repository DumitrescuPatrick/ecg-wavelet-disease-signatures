# ECG wavelet analysis in PTB-XL

This repository contains Python source code for a study of intermediate-magnitude wavelet components in 12-lead ECGs. The study asks whether adding these components to the largest coefficients within each frequency band improves discrimination of six ECG annotations in PTB-XL.

## Download the code

Download [ECG_Wavelet_Code_Only.zip](./ECG_Wavelet_Code_Only.zip) and unzip it to browse the 68 Python source files. The archive includes code for ECG preprocessing, wavelet reconstruction, feature extraction, model fitting, statistical comparisons, and testing.

## Primary comparison

- **D** reconstructs the ECG using the largest 10% of eligible coefficients by magnitude within each record, lead, and frequency band.
- **DI** also includes coefficients ranked from the 50th to the 90th percentile.

Both representations use the same feature definitions. The primary analysis compares their AUROCs on the held-out PTB-XL test fold, with uncertainty estimated by resampling patients.

## Data and reproducibility

This is a source-code release. Running the full study also requires the study configuration, software environment, and separately obtained data. The manuscript and patient-level data are excluded from this repository.

- [PTB-XL, version 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
- [PTB-XL+, version 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/)

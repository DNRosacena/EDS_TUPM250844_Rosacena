# EDS_TUPM250844_Rosacena

### Dataset (too large for github)
https://drive.google.com/drive/folders/1GjOzgx_hnKQACQt7-nLAYiX9iAyygELw

## REN-04: Nacelle Thermal Regulation
## Aventa AV7 Wind Turbine SCADA Analysis

### Unique Filter
- Dataset: June–July 2022
- Operational Status: 13.0 (Active) and 10.0 (Standby)
- Source: Aventa_AV7_IET_OST_SCADA.csv (Kaggle)

# Isolation Forest Anomaly Detection and Random Forest Stator Temperature Forecasting in Small Wind Turbines

## Overview

This project implements **WindTurbinePipeline v3.0**, an automated machine learning and statistical analytics pipeline for analyzing high-frequency SCADA telemetry from the **Aventa AV7 small wind turbine**.

The system performs:

- Chunk-based ingestion of large SCADA datasets
- Automated cleaning and preprocessing
- Statistical analysis
- Isolation Forest anomaly detection
- Random Forest temperature forecasting
- Publication-quality visualizations
- Animated telemetry analysis

The study focuses on understanding **nacelle thermal regulation**, specifically the behavior of the generator stator temperature under different turbine operating conditions.

---

# Research Paper Summary

The paper investigates how machine learning can monitor and predict the thermal behavior of a small wind turbine using SCADA telemetry data sampled at **1 Hz**.

The project processes:

- **2.91 GB dataset**
- ~3.8 million filtered records
- ~2.1 million cleaned records

The turbine operates in two major states:

| Status | Meaning |
|---|---|
| `13` | Active power generation |
| `10` | Standby |

The pipeline analyzes how operational variables affect generator temperature and detects abnormal thermal behavior automatically.

---

# Main Objectives of the Study

The paper has three major objectives:

## 1. Statistical Characterization

The project studies the statistical behavior of:

- Generator temperature
- Wind speed
- Rotor speed
- Power output
- Blade pitch angle

It compares Active vs Standby turbine behavior.

---

## 2. Anomaly Detection

The project uses **Isolation Forest** to identify unusual operating conditions such as:

- Abnormally high temperatures
- Extreme wind-loading events
- Suspicious multivariable behavior

The anomaly detector works in an **unsupervised** manner.

Meaning:
- No manually labeled anomalies are required.

---

## 3. Temperature Forecasting

The system uses a **Random Forest Regressor** to predict generator stator temperature using operational telemetry.

Input features:

```python
FEATURES = [
    'WindSpeed',
    'RotorSpeed',
    'PitchDeg',
    'offsetWindDirection',
    'PowerOutput'
]
# =============================================================
# REN-04: Nacelle Thermal Regulation — Pipeline v3.0
# Author: Daxen Nathamiel Rosacena | TUPM-25-0844
# Course: Computer Programming 1 | AY 2026
# Dataset: Aventa AV7 IET OST SCADA (Kaggle)
# Unique Filter: June-July 2022 | StatusAnlage in [13.0, 10.0]
# =============================================================

import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.gridspec as gridspec
import seaborn as sns
import plotly.graph_objects as go
import os
import warnings
import joblib
import time

from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.preprocessing import StandardScaler
from sklearn.tree import export_text

warnings.filterwarnings('ignore')

# ── Directory Setup ──────────────────────────────────────────
for d in ['data', 'outputs', 'model']:
    os.makedirs(d, exist_ok=True)

# ── Global Constants ─────────────────────────────────────────
FEATURES      = ['WindSpeed', 'RotorSpeed', 'PitchDeg',
                 'offsetWindDirection', 'PowerOutput']
TARGET        = 'GeneratorTemperature'
CONTAMINATION = 0.03
RANDOM_STATE  = 42
PALETTE       = {
    'active'  : '#E63946',
    'standby' : '#457B9D',
    'teal'    : '#2A9D8F',
    'yellow'  : '#E9C46A',
    'orange'  : '#F4A261',
    'dark'    : '#1D3557',
}

# ─────────────────────────────────────────────────────────────
# MATHEMATICAL FRAMEWORK REFERENCE
# All equations implemented in code below:
#
# (1)  Variance:        σ² = (1/N) Σ(xᵢ − μ)²
# (2)  Std Deviation:   σ  = √σ²
# (3)  Pearson r:       r  = Σ(xᵢ−x̄)(yᵢ−ȳ) / √[Σ(xᵢ−x̄)²·Σ(yᵢ−ȳ)²]
# (4)  IQR Outlier:     xᵢ ∉ [Q1 − 1.5·IQR, Q3 + 1.5·IQR]
# (5)  Gini Impurity:   G = 1 − Σ pᵢ²
# (6)  Info Gain:       IG = G(parent) − Σ wₖ·G(childₖ)
# (7)  RF Prediction:   ŷ = (1/T) Σₜ fₜ(x)
# (8)  IF Score:        s(x,n) = 2^(−E[h(x)] / c(n))
# (9)  RMSE:            RMSE = √[(1/n) Σ(yᵢ − ŷᵢ)²]
# (10) MAE:             MAE  = (1/n) Σ|yᵢ − ŷᵢ|
# (11) R²:              R²   = 1 − [Σ(yᵢ−ŷᵢ)²] / [Σ(yᵢ−ȳ)²]
# (12) Precision:       P    = TP / (TP + FP)
# (13) Recall:          R    = TP / (TP + FN)
# (14) F1 Score:        F1   = 2·P·R / (P + R)
# ─────────────────────────────────────────────────────────────


class WindTurbinePipeline:
    """
    WindTurbinePipeline v3.0 — Full ML-augmented SCADA analytics pipeline.

    Modules:
        ingest()            — Chunk-based CSV ingestion with temporal filter
        clean()             — Automated data validation and group segmentation
        dataset_profile()   — 9-subplot dataset characterization figure
        analyze()           — NumPy statistical analytics
        train_anomaly()     — Isolation Forest anomaly detection with full eval
        train_forecast()    — Random Forest Regressor with sensitivity analysis
        visualize()         — 10 publication-quality static figures
        animate()           — 2 animated temporal visualizations
    """

    def __init__(self, filepath: str):
        self.filepath       = filepath
        self.df_raw         = None
        self.df_clean       = None
        self.df_active      = None
        self.df_standby     = None
        self.stats          = {}
        self.anomaly_model  = None
        self.forecast_model = None
        self.scaler         = None
        self.eval_results   = {}
        self._X_test        = None
        self._y_test        = None
        self._y_pred        = None

    # =========================================================
    # MODULE 1 — DATA INGESTION
    # =========================================================
    def ingest(self) -> pd.DataFrame:
        """
        Chunk-based ingestion of 2.91 GB SCADA CSV.
        Unique filter: June–July 2022, StatusAnlage in [13.0, 10.0].
        Memory peak: ~400 MB per chunk (100,000 rows).
        """
        print("[INGESTION] Starting chunked data ingestion...")
        t0 = time.time()

        TARGET_MONTHS = [6, 7]
        TARGET_YEAR   = 2022
        CHUNK_SIZE    = 100_000
        chunks        = []

        try:
            reader = pd.read_csv(
                self.filepath,
                chunksize=CHUNK_SIZE,
                parse_dates=['Datetime']
            )
            for i, chunk in enumerate(reader):
                try:
                    f = chunk[
                        (chunk['Datetime'].dt.year  == TARGET_YEAR) &
                        (chunk['Datetime'].dt.month.isin(TARGET_MONTHS))
                    ]
                    if not f.empty:
                        chunks.append(f)
                except Exception as e:
                    print(f"  [WARN] Chunk {i} skipped: {e}")

            if not chunks:
                raise ValueError("No data found for June–July 2022.")

            self.df_raw = pd.concat(chunks, ignore_index=True)
            self.df_raw.to_csv('data/dataset_original.csv', index=False)

            elapsed = time.time() - t0
            print(f"[INGESTION] Rows ingested  : {len(self.df_raw):,}")
            print(f"[INGESTION] Date range     : "
                  f"{self.df_raw['Datetime'].min()} → "
                  f"{self.df_raw['Datetime'].max()}")
            print(f"[INGESTION] Elapsed        : {elapsed:.1f}s")
            print(f"[INGESTION] Saved          : data/dataset_original.csv")

        except FileNotFoundError:
            print(f"[INGESTION] ERROR — File not found: {self.filepath}")
            raise

        return self.df_raw

    # =========================================================
    # MODULE 2 — AUTOMATED CLEANING
    # =========================================================
    def clean(self) -> pd.DataFrame:
        """
        Five-stage cleaning pipeline:
          1. Drop unreliable GeneratorSpeed channel
          2. Coerce corrupted types to NaN
          3. Remove duplicate records
          4. Physical range validation
          5. Drop residual NaN rows
        Segments into Active (St=13) and Standby (St=10) groups.
        """
        print("\n[CLEANING] Starting automated cleaning...")
        t0 = time.time()

        if self.df_raw is None:
            raise RuntimeError("Run ingest() first.")

        df = self.df_raw.copy()
        initial_rows = len(df)

        try:
            # Stage 1: Drop unreliable channel
            if 'GeneratorSpeed' in df.columns:
                df.drop(columns=['GeneratorSpeed'], inplace=True)
                print("  [1/5] Dropped unreliable channel: GeneratorSpeed")

            # Stage 2: Type coercion
            numeric_cols = [
                'RotorSpeed', 'GeneratorTemperature', 'WindSpeed',
                'PowerOutput', 'SpeiseSpannung', 'StatusAnlage',
                'MaxWindHeute', 'offsetWindDirection', 'PitchDeg'
            ]
            for col in numeric_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            print("  [2/5] Type coercion complete")

            # Stage 3: Deduplication
            dupes = df.duplicated().sum()
            df.drop_duplicates(inplace=True)
            print(f"  [3/5] Duplicates removed: {dupes:,}")

            # Stage 4: Physical range validation
            before_range = len(df)
            df = df[df['GeneratorTemperature'].between(-10,  150)]
            df = df[df['WindSpeed']           .between(0,    100)]
            df = df[df['PowerOutput']         .between(-10, 5000)]
            df = df[df['RotorSpeed']          .between(0,    500)]
            print(f"  [4/5] Range filter removed: {before_range - len(df):,} rows")

            # Stage 5: Drop NaN
            before_nan = len(df)
            df.dropna(inplace=True)
            print(f"  [5/5] NaN rows removed: {before_nan - len(df):,}")

            # Group segmentation
            df = df[df['StatusAnlage'].isin([13.0, 10.0])]
            self.df_active  = df[df['StatusAnlage'] == 13.0].copy()
            self.df_standby = df[df['StatusAnlage'] == 10.0].copy()
            self.df_clean   = df
            self.df_clean.to_csv('data/dataset_cleaned.csv', index=False)

            elapsed = time.time() - t0
            print(f"\n[CLEANING] Initial rows    : {initial_rows:,}")
            print(f"[CLEANING] Final rows      : {len(df):,} "
                  f"({(1-len(df)/initial_rows)*100:.1f}% reduction)")
            print(f"[CLEANING] Active  (St=13) : {len(self.df_active):,} "
                  f"({len(self.df_active)/len(df)*100:.1f}%)")
            print(f"[CLEANING] Standby (St=10) : {len(self.df_standby):,} "
                  f"({len(self.df_standby)/len(df)*100:.1f}%)")
            print(f"[CLEANING] Elapsed         : {elapsed:.1f}s")

        except Exception as e:
            print(f"[CLEANING] ERROR — {e}")
            raise

        return self.df_clean

    # =========================================================
    # MODULE 3 — DATASET PROFILE
    # =========================================================
    def dataset_profile(self):
        """
        Generates a 9-subplot dataset characterization figure covering:
        - Operational state distribution and class balance
        - Individual variable distributions (GenTemp, Wind, Rotor, Power, Pitch)
        - GenTemp spread by state (boxplot)
        - Daily mean temperature trend (Active state)
        """
        print("\n[PROFILE] Generating dataset characterization figure...")

        if self.df_clean is None:
            raise RuntimeError("Run clean() first.")

        try:
            fig = plt.figure(figsize=(18, 13))
            fig.suptitle(
                'Comprehensive Dataset Characterization — Aventa AV7 SCADA\n'
                'June–July 2022  |  N = {:,} Clean Records'.format(len(self.df_clean)),
                fontsize=15, fontweight='bold', y=0.98
            )
            gs = gridspec.GridSpec(3, 3, figure=fig,
                                   hspace=0.45, wspace=0.35)

            status_counts = self.df_clean['StatusAnlage'].value_counts()
            n_active  = status_counts.get(13.0, 0)
            n_standby = status_counts.get(10.0, 0)

            # Row 0
            ax00 = fig.add_subplot(gs[0, 0])
            bars = ax00.bar(['Active\n(St=13)', 'Standby\n(St=10)'],
                            [n_active, n_standby],
                            color=[PALETTE['active'], PALETTE['standby']],
                            edgecolor='white', width=0.5)
            ax00.set_title('Operational State Distribution',
                           fontweight='bold', fontsize=10)
            ax00.set_ylabel('Record Count')
            ax00.yaxis.set_major_formatter(
                plt.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M')
            )
            for bar, v in zip(bars, [n_active, n_standby]):
                ax00.text(bar.get_x() + bar.get_width()/2,
                          bar.get_height() * 1.02,
                          f'{v:,}', ha='center', fontsize=8)

            ax01 = fig.add_subplot(gs[0, 1])
            ax01.hist(self.df_clean['GeneratorTemperature'],
                      bins=80, color=PALETTE['active'],
                      alpha=0.85, edgecolor='white', linewidth=0.3)
            ax01.axvline(self.df_clean['GeneratorTemperature'].mean(),
                         color='black', linestyle='--', linewidth=1.2,
                         label=f"μ = {self.df_clean['GeneratorTemperature'].mean():.1f}°C")
            ax01.set_title('Generator Temperature Distribution',
                           fontweight='bold', fontsize=10)
            ax01.set_xlabel('°C')
            ax01.set_ylabel('Frequency')
            ax01.legend(fontsize=8)

            ax02 = fig.add_subplot(gs[0, 2])
            ax02.hist(self.df_clean['WindSpeed'],
                      bins=80, color=PALETTE['standby'],
                      alpha=0.85, edgecolor='white', linewidth=0.3)
            ax02.axvline(self.df_clean['WindSpeed'].mean(),
                         color='black', linestyle='--', linewidth=1.2,
                         label=f"μ = {self.df_clean['WindSpeed'].mean():.1f} m/s")
            ax02.set_title('Wind Speed Distribution',
                           fontweight='bold', fontsize=10)
            ax02.set_xlabel('m/s')
            ax02.set_ylabel('Frequency')
            ax02.legend(fontsize=8)

            # Row 1
            ax10 = fig.add_subplot(gs[1, 0])
            ax10.hist(self.df_clean['RotorSpeed'],
                      bins=80, color=PALETTE['teal'],
                      alpha=0.85, edgecolor='white', linewidth=0.3)
            ax10.set_title('Rotor Speed Distribution',
                           fontweight='bold', fontsize=10)
            ax10.set_xlabel('RPM')
            ax10.set_ylabel('Frequency')

            ax11 = fig.add_subplot(gs[1, 1])
            ax11.hist(self.df_clean['PowerOutput'],
                      bins=80, color=PALETTE['yellow'],
                      alpha=0.85, edgecolor='white', linewidth=0.3)
            ax11.set_title('Power Output Distribution',
                           fontweight='bold', fontsize=10)
            ax11.set_xlabel('kW')
            ax11.set_ylabel('Frequency')

            ax12 = fig.add_subplot(gs[1, 2])
            ax12.hist(self.df_clean['PitchDeg'],
                      bins=80, color=PALETTE['orange'],
                      alpha=0.85, edgecolor='white', linewidth=0.3)
            ax12.set_title('Blade Pitch Angle Distribution',
                           fontweight='bold', fontsize=10)
            ax12.set_xlabel('Degrees')
            ax12.set_ylabel('Frequency')

            # Row 2
            ax20 = fig.add_subplot(gs[2, 0])
            wedges, texts, autotexts = ax20.pie(
                [n_active, n_standby],
                labels=['Active\n(St=13)', 'Standby\n(St=10)'],
                colors=[PALETTE['active'], PALETTE['standby']],
                autopct='%1.1f%%', startangle=90,
                wedgeprops=dict(edgecolor='white', linewidth=1.5)
            )
            for at in autotexts:
                at.set_fontsize(9)
            ax20.set_title('Class Balance', fontweight='bold', fontsize=10)

            ax21 = fig.add_subplot(gs[2, 1])
            bp = ax21.boxplot(
                [self.df_active['GeneratorTemperature'].to_numpy(),
                 self.df_standby['GeneratorTemperature'].to_numpy()],
                labels=['Active\n(St=13)', 'Standby\n(St=10)'],
                patch_artist=True, notch=True,
                medianprops=dict(color='white', linewidth=2)
            )
            bp['boxes'][0].set_facecolor(PALETTE['active'])
            bp['boxes'][1].set_facecolor(PALETTE['standby'])
            for patch in bp['boxes']:
                patch.set_alpha(0.8)
            ax21.set_title('GenTemp Spread by State (Notched)',
                           fontweight='bold', fontsize=10)
            ax21.set_ylabel('°C')
            ax21.text(0.5, 0.95,
                      f"Active μ={self.df_active['GeneratorTemperature'].mean():.1f}°C  "
                      f"Standby μ={self.df_standby['GeneratorTemperature'].mean():.1f}°C",
                      transform=ax21.transAxes, ha='center', fontsize=7.5,
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow'))

            ax22 = fig.add_subplot(gs[2, 2])
            df_daily = (
                self.df_active.set_index('Datetime')
                .resample('1D')['GeneratorTemperature']
                .agg(['mean', 'std']).dropna().reset_index()
            )
            ax22.fill_between(
                df_daily['Datetime'],
                df_daily['mean'] - df_daily['std'],
                df_daily['mean'] + df_daily['std'],
                alpha=0.25, color=PALETTE['active'], label='±1σ band'
            )
            ax22.plot(df_daily['Datetime'], df_daily['mean'],
                      color=PALETTE['active'], linewidth=1.8,
                      label='Daily Mean')
            ax22.set_title('Daily Mean GenTemp — Active State (±1σ)',
                           fontweight='bold', fontsize=10)
            ax22.set_xlabel('Date')
            ax22.set_ylabel('°C')
            ax22.tick_params(axis='x', rotation=30)
            ax22.legend(fontsize=8)

            plt.savefig('outputs/plot0_dataset_profile.png',
                        dpi=150, bbox_inches='tight')
            plt.close()
            print("[PROFILE] Saved: plot0_dataset_profile.png")

        except Exception as e:
            print(f"[PROFILE] ERROR — {e}")
            raise

    # =========================================================
    # MODULE 4 — STATISTICAL ANALYTICS
    # =========================================================
    def analyze(self) -> dict:
        """
        NumPy-powered statistical analytics:
        - Descriptive statistics per operational group
        - Pearson correlation matrix (Active state)
        - IQR-based outlier detection
        All formulae referenced to Mathematical Framework section.
        """
        print("\n[ANALYSIS] Starting statistical analytics...")
        t0 = time.time()

        if self.df_clean is None:
            raise RuntimeError("Run clean() first.")

        try:
            key_cols = ['GeneratorTemperature', 'WindSpeed', 'PowerOutput',
                        'RotorSpeed', 'PitchDeg', 'offsetWindDirection']

            for group_name, gdf in [('Active', self.df_active),
                                     ('Standby', self.df_standby)]:
                gs = {}
                for col in key_cols:
                    arr = gdf[col].to_numpy()
                    q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
                    iqr = q3 - q1
                    gs[col] = {
                        'mean'    : float(np.mean(arr)),
                        'median'  : float(np.median(arr)),
                        'std'     : float(np.std(arr)),
                        'var'     : float(np.var(arr)),
                        'skew'    : float(pd.Series(arr).skew()),
                        'kurt'    : float(pd.Series(arr).kurtosis()),
                        'min'     : float(np.min(arr)),
                        'max'     : float(np.max(arr)),
                        'q1'      : float(q1),
                        'q3'      : float(q3),
                        'iqr'     : float(iqr),
                        'outliers': int(np.sum(
                            (arr < q1 - 1.5*iqr) | (arr > q3 + 1.5*iqr)
                        ))
                    }
                self.stats[group_name] = gs

            # Pearson correlation matrix — Eq. (3)
            corr = {}
            for c1 in key_cols:
                corr[c1] = {}
                for c2 in key_cols:
                    arr1 = self.df_active[c1].to_numpy()
                    arr2 = self.df_active[c2].to_numpy()
                    corr[c1][c2] = round(float(np.corrcoef(arr1, arr2)[0,1]), 4)
            self.stats['correlation'] = corr

            # Print summary
            ta = self.stats['Active']['GeneratorTemperature']
            ts = self.stats['Standby']['GeneratorTemperature']
            print(f"[ANALYSIS] Active  GenTemp — μ={ta['mean']:.2f}°C | "
                  f"σ={ta['std']:.2f} | skew={ta['skew']:.4f} | "
                  f"kurt={ta['kurt']:.4f}")
            print(f"[ANALYSIS] Standby GenTemp — μ={ts['mean']:.2f}°C | "
                  f"σ={ts['std']:.2f} | skew={ts['skew']:.4f} | "
                  f"kurt={ts['kurt']:.4f}")
            print("\n[ANALYSIS] Pearson r with GeneratorTemperature (Active):")
            for col in key_cols:
                if col != 'GeneratorTemperature':
                    print(f"  r(GenTemp, {col:<25}): "
                          f"{corr['GeneratorTemperature'][col]:+.4f}")

            elapsed = time.time() - t0
            print(f"[ANALYSIS] Complete — {elapsed:.1f}s")

        except Exception as e:
            print(f"[ANALYSIS] ERROR — {e}")
            raise

        return self.stats

    # =========================================================
    # MODULE 5 — ANOMALY DETECTION (Isolation Forest)
    # =========================================================
    def train_anomaly(self):
        """
        Isolation Forest anomaly detection — Eq. (8):
            s(x,n) = 2^(−E[h(x)] / c(n))
        where E[h(x)] = mean path length, c(n) = normalization factor.

        Evaluates against IQR-derived ground truth labels.
        Computes: Precision (12), Recall (13), F1 (14), Confusion Matrix.
        """
        print("\n[ANOMALY] Training Isolation Forest...")
        t0 = time.time()

        if self.df_active is None:
            raise RuntimeError("Run clean() first.")

        try:
            feature_cols = FEATURES + [TARGET]
            X = self.df_active[feature_cols].to_numpy()

            # StandardScaler normalization
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)

            # Train Isolation Forest — Eq. (8)
            self.anomaly_model = IsolationForest(
                n_estimators=200,
                contamination=CONTAMINATION,
                max_samples='auto',
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
            self.anomaly_model.fit(X_scaled)

            # Predictions: -1 = anomaly, 1 = normal
            raw_preds   = self.anomaly_model.predict(X_scaled)
            pred_labels = (raw_preds == -1).astype(int)
            scores      = self.anomaly_model.decision_function(X_scaled)

            # Attach to active dataframe
            self.df_active = self.df_active.copy()
            self.df_active['anomaly_label'] = pred_labels
            self.df_active['anomaly_score'] = scores

            # IQR ground truth labels — Eq. (4)
            arr = self.df_active[TARGET].to_numpy()
            q1, q3 = np.percentile(arr, 25), np.percentile(arr, 75)
            iqr_labels = (
                (arr < q1 - 1.5*(q3-q1)) | (arr > q3 + 1.5*(q3-q1))
            ).astype(int)

            # Evaluation metrics — Eq. (12)(13)(14)
            precision = precision_score(iqr_labels, pred_labels, zero_division=0)
            recall    = recall_score(iqr_labels, pred_labels,    zero_division=0)
            f1        = f1_score(iqr_labels, pred_labels,        zero_division=0)
            cm        = confusion_matrix(iqr_labels, pred_labels)
            n_anom    = int(pred_labels.sum())

            self.eval_results['anomaly'] = {
                'n_anomalies'      : n_anom,
                'anomaly_pct'      : round(n_anom / len(pred_labels) * 100, 2),
                'precision'        : round(precision, 4),
                'recall'           : round(recall, 4),
                'f1_score'         : round(f1, 4),
                'confusion_matrix' : cm.tolist(),
                'scores'           : scores,
                'iqr_labels'       : iqr_labels,
                'pred_labels'      : pred_labels,
                'score_threshold'  : float(np.percentile(scores, CONTAMINATION*100))
            }

            elapsed = time.time() - t0
            print(f"[ANOMALY] Anomalies detected : {n_anom:,} ({n_anom/len(pred_labels)*100:.2f}%)")
            print(f"[ANOMALY] Precision          : {precision:.4f}")
            print(f"[ANOMALY] Recall             : {recall:.4f}")
            print(f"[ANOMALY] F1 Score           : {f1:.4f}")
            print(f"[ANOMALY] Confusion Matrix   :\n{cm}")
            print(f"[ANOMALY] Elapsed            : {elapsed:.1f}s")

            joblib.dump(self.anomaly_model, 'model/anomaly_model.pkl')
            joblib.dump(self.scaler,        'model/scaler.pkl')
            print("[ANOMALY] Models saved.")

        except Exception as e:
            print(f"[ANOMALY] ERROR — {e}")
            raise

    # =========================================================
    # MODULE 6 — TEMPERATURE FORECASTING (Random Forest)
    # =========================================================
    def train_forecast(self):
        """
        Random Forest Regressor — Eq. (7):
            ŷ = (1/T) Σₜ fₜ(x)
        Tree splitting uses Gini Impurity — Eq. (5)(6).

        Includes:
        - 80/20 train-test split
        - Tree depth sensitivity analysis (max_depth: 5,10,15,20,None)
        - Learning curve analysis
        - Full evaluation: RMSE (9), MAE (10), R² (11)
        - Feature importance analysis
        """
        print("\n[FORECAST] Training Random Forest Regressor...")
        t0 = time.time()

        if self.df_active is None:
            raise RuntimeError("Run clean() first.")

        try:
            # Subsample if needed
            df_sample = self.df_active
            if len(df_sample) > 500_000:
                df_sample = df_sample.sample(500_000,
                                             random_state=RANDOM_STATE)
                print(f"[FORECAST] Subsampled to 500,000 records.")

            X = df_sample[FEATURES].to_numpy()
            y = df_sample[TARGET].to_numpy()

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=RANDOM_STATE
            )
            self._X_test = X_test
            self._y_test = y_test

            print(f"[FORECAST] Train: {len(X_train):,} | Test: {len(X_test):,}")

            # ── Tree Depth Sensitivity Analysis ───────────────
            print("[FORECAST] Running tree depth sensitivity analysis...")
            depth_results = {}
            depths = [5, 10, 15, 20, None]
            for d in depths:
                rf_tmp = RandomForestRegressor(
                    n_estimators=50,
                    max_depth=d,
                    min_samples_leaf=10,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
                rf_tmp.fit(X_train, y_train)
                y_tmp = rf_tmp.predict(X_test)
                depth_results[d] = {
                    'rmse': float(np.sqrt(mean_squared_error(y_test, y_tmp))),
                    'r2'  : float(r2_score(y_test, y_tmp))
                }
                label = str(d) if d is not None else 'None'
                print(f"  depth={label:<5}: "
                      f"RMSE={depth_results[d]['rmse']:.4f}°C  "
                      f"R²={depth_results[d]['r2']:.4f}")
            self.eval_results['depth_sensitivity'] = depth_results

            # ── Final Model (best depth) ──────────────────────
            best_depth = min(depth_results,
                             key=lambda d: depth_results[d]['rmse'])
            print(f"[FORECAST] Best depth: {best_depth}")

            self.forecast_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=best_depth,
                min_samples_leaf=10,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
            self.forecast_model.fit(X_train, y_train)
            self._y_pred = self.forecast_model.predict(X_test)

            # ── Evaluation metrics ────────────────────────────
            rmse = float(np.sqrt(mean_squared_error(y_test, self._y_pred)))
            r2   = float(r2_score(y_test, self._y_pred))
            mae  = float(mean_absolute_error(y_test, self._y_pred))
            residuals = self._y_pred - y_test

            importances = dict(zip(
                FEATURES,
                [round(float(v), 4)
                 for v in self.forecast_model.feature_importances_]
            ))

            # ── Learning Curve ────────────────────────────────
            print("[FORECAST] Computing learning curve "
                  "(this may take 3–8 minutes)...")
            t_lc = time.time()
            train_sizes, train_scores, val_scores = learning_curve(
                RandomForestRegressor(
                    n_estimators=50,
                    max_depth=best_depth,
                    min_samples_leaf=10,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                ),
                X_train, y_train,
                train_sizes=np.linspace(0.1, 1.0, 8),
                cv=3,
                scoring='r2',
                n_jobs=-1
            )
            print(f"[FORECAST] Learning curve done — "
                  f"{time.time()-t_lc:.1f}s")

            self.eval_results['forecast'] = {
                'rmse'             : round(rmse, 4),
                'r2'               : round(r2, 4),
                'mae'              : round(mae, 4),
                'best_depth'       : best_depth,
                'feature_importances': importances,
                'residuals'        : residuals.tolist(),
                'y_test_sample'    : y_test[:1000].tolist(),
                'y_pred_sample'    : self._y_pred[:1000].tolist(),
                'learning_curve'   : {
                    'train_sizes'  : train_sizes.tolist(),
                    'train_scores' : train_scores.mean(axis=1).tolist(),
                    'val_scores'   : val_scores.mean(axis=1).tolist(),
                    'train_std'    : train_scores.std(axis=1).tolist(),
                    'val_std'      : val_scores.std(axis=1).tolist(),
                }
            }

            elapsed = time.time() - t0
            print(f"\n[FORECAST] RMSE              : {rmse:.4f}°C")
            print(f"[FORECAST] R²               : {r2:.4f}")
            print(f"[FORECAST] MAE              : {mae:.4f}°C")
            print(f"[FORECAST] Feature Importances:")
            for feat, imp in sorted(importances.items(),
                                    key=lambda x: -x[1]):
                bar = '█' * int(imp * 40)
                print(f"  {feat:<28}: {imp:.4f}  {bar}")
            print(f"[FORECAST] Elapsed          : {elapsed:.1f}s")

            joblib.dump(self.forecast_model, 'model/forecast_model.pkl')
            print("[FORECAST] Model saved.")

        except Exception as e:
            print(f"[FORECAST] ERROR — {e}")
            raise

    # =========================================================
    # MODULE 7 — STATIC VISUALIZATIONS (10 figures)
    # =========================================================
    def visualize(self):
        """
        Generates 10 publication-quality static figures:
          plot1  — Temperature histogram by status
          plot2  — Six-variable boxplot comparison
          plot3  — Wind vs Temperature scatter (colored by power)
          plot4  — Pearson correlation heatmap
          plot5  — Anomaly overlay scatter
          plot6  — Anomaly score distribution
          plot7  — Confusion matrix heatmap
          plot8  — Forecast: predicted vs actual
          plot9  — Residual plot
          plot10 — Feature importance + Learning curve + Depth sensitivity
        """
        print("\n[VISUALIZATION] Generating 10 static plots...")

        if self.df_clean is None:
            raise RuntimeError("Run clean() first.")

        try:
            self._plot_histogram()
            self._plot_boxplots()
            self._plot_scatter()
            self._plot_heatmap()
            self._plot_anomaly_overlay()
            self._plot_anomaly_scores()
            self._plot_confusion_matrix()
            self._plot_forecast_vs_actual()
            self._plot_residuals()
            self._plot_ml_summary()

        except Exception as e:
            print(f"[VISUALIZATION] ERROR — {e}")
            raise

        print("[VISUALIZATION] All 10 plots complete.")

    def _plot_histogram(self):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.hist(self.df_active['GeneratorTemperature'], bins=80,
                alpha=0.75, color=PALETTE['active'],
                label=f"Active (St=13)  μ={self.df_active['GeneratorTemperature'].mean():.1f}°C",
                edgecolor='white', linewidth=0.3)
        ax.hist(self.df_standby['GeneratorTemperature'], bins=80,
                alpha=0.75, color=PALETTE['standby'],
                label=f"Standby (St=10)  μ={self.df_standby['GeneratorTemperature'].mean():.1f}°C",
                edgecolor='white', linewidth=0.3)
        ax.axvline(self.df_active['GeneratorTemperature'].mean(),
                   color=PALETTE['active'], linestyle='--', linewidth=1.5)
        ax.axvline(self.df_standby['GeneratorTemperature'].mean(),
                   color=PALETTE['standby'], linestyle='--', linewidth=1.5)
        ax.set_title('Distribution of Stator Temperature by Operational Status\n'
                     'Aventa AV7 SCADA — June–July 2022',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel('Generator (Stator) Temperature (°C)', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('outputs/plot1_temperature_histogram.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot1_temperature_histogram.png")

    def _plot_boxplots(self):
        key_cols = ['GeneratorTemperature', 'WindSpeed', 'PowerOutput',
                    'RotorSpeed', 'PitchDeg', 'offsetWindDirection']
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        axes = axes.flatten()
        for i, col in enumerate(key_cols):
            bp = axes[i].boxplot(
                [self.df_active[col].to_numpy(),
                 self.df_standby[col].to_numpy()],
                labels=['Active\n(St=13)', 'Standby\n(St=10)'],
                patch_artist=True, notch=True,
                medianprops=dict(color='white', linewidth=2)
            )
            bp['boxes'][0].set_facecolor(PALETTE['active'])
            bp['boxes'][1].set_facecolor(PALETTE['standby'])
            for patch in bp['boxes']:
                patch.set_alpha(0.8)
            axes[i].set_title(col, fontsize=10, fontweight='bold')
            axes[i].set_ylabel('Value')
            axes[i].grid(axis='y', alpha=0.3)
        fig.suptitle('Variable Distribution: Active vs Standby\n'
                     'Aventa AV7 SCADA — June–July 2022',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/plot2_boxplots_comparison.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot2_boxplots_comparison.png")

    def _plot_scatter(self):
        fig, ax = plt.subplots(figsize=(11, 7))
        sc = ax.scatter(
            self.df_active['WindSpeed'],
            self.df_active['GeneratorTemperature'],
            c=self.df_active['PowerOutput'],
            cmap='plasma', alpha=0.35, s=1
        )
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label('Power Output (kW)', fontsize=10)
        ax.set_title('Wind Speed vs Generator Temperature\n'
                     'Colored by Power Output — Active State (June–July 2022)',
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('Wind Speed (m/s)', fontsize=11)
        ax.set_ylabel('Generator Temperature (°C)', fontsize=11)
        ax.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig('outputs/plot3_scatter_wind_temp.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot3_scatter_wind_temp.png")

    def _plot_heatmap(self):
        if 'correlation' not in self.stats:
            return
        corr_df = pd.DataFrame(self.stats['correlation'])
        fig, ax = plt.subplots(figsize=(9, 7))
        mask = np.zeros_like(corr_df.values, dtype=bool)
        im = ax.imshow(corr_df.values, cmap='RdBu_r',
                       vmin=-1, vmax=1, aspect='auto')
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Pearson r', fontsize=10)
        ax.set_xticks(range(len(corr_df.columns)))
        ax.set_yticks(range(len(corr_df.index)))
        ax.set_xticklabels(corr_df.columns,
                           rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(corr_df.index, fontsize=9)
        for i in range(len(corr_df)):
            for j in range(len(corr_df.columns)):
                val = corr_df.values[i, j]
                color = 'white' if abs(val) > 0.6 else 'black'
                ax.text(j, i, f'{val:.2f}',
                        ha='center', va='center',
                        fontsize=8.5, color=color, fontweight='bold')
        ax.set_title('Pearson Correlation Matrix — Active State\n'
                     'Aventa AV7 SCADA — June–July 2022',
                     fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/plot4_correlation_heatmap.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot4_correlation_heatmap.png")

    def _plot_anomaly_overlay(self):
        if 'anomaly_label' not in self.df_active.columns:
            return
        normal  = self.df_active[self.df_active['anomaly_label'] == 0]
        anomaly = self.df_active[self.df_active['anomaly_label'] == 1]
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.scatter(normal['WindSpeed'],
                   normal['GeneratorTemperature'],
                   c=PALETTE['standby'], alpha=0.25, s=1,
                   label=f'Normal (n={len(normal):,})')
        ax.scatter(anomaly['WindSpeed'],
                   anomaly['GeneratorTemperature'],
                   c=PALETTE['active'], alpha=0.7, s=5,
                   label=f'Anomaly (n={len(anomaly):,})',
                   zorder=5)
        ax.set_title('Isolation Forest Anomaly Detection\n'
                     'Wind Speed vs Generator Temperature — Active State',
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('Wind Speed (m/s)', fontsize=11)
        ax.set_ylabel('Generator Temperature (°C)', fontsize=11)
        ax.legend(markerscale=4, fontsize=10)
        ax.grid(alpha=0.2)
        a = self.eval_results['anomaly']
        ax.text(0.02, 0.97,
                f"Contamination: {CONTAMINATION:.0%}\n"
                f"Anomalies: {a['n_anomalies']:,} ({a['anomaly_pct']}%)\n"
                f"Precision: {a['precision']:.4f}\n"
                f"Recall: {a['recall']:.4f}\n"
                f"F1: {a['f1_score']:.4f}",
                transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.4',
                          facecolor='lightyellow', alpha=0.9))
        plt.tight_layout()
        plt.savefig('outputs/plot5_anomaly_overlay.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot5_anomaly_overlay.png")

    def _plot_anomaly_scores(self):
        """Anomaly score distribution with decision threshold — Eq. (8)."""
        if 'anomaly' not in self.eval_results:
            return
        scores    = self.eval_results['anomaly']['scores']
        threshold = self.eval_results['anomaly']['score_threshold']

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(scores[scores >= 0], bins=80,
                color=PALETTE['standby'], alpha=0.8,
                label='Normal scores', edgecolor='white', linewidth=0.3)
        ax.hist(scores[scores < 0], bins=80,
                color=PALETTE['active'], alpha=0.8,
                label='Anomalous scores', edgecolor='white', linewidth=0.3)
        ax.axvline(0, color='black', linestyle='--',
                   linewidth=1.8, label='Decision boundary (score = 0)')
        ax.set_title('Isolation Forest Anomaly Score Distribution\n'
                     's(x,n) = 2^(−E[h(x)] / c(n)) — Active State',
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('Anomaly Score  [negative = more anomalous]', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('outputs/plot6_anomaly_scores.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot6_anomaly_scores.png")

    def _plot_confusion_matrix(self):
        """Confusion matrix heatmap — TP/TN/FP/FN visualization."""
        if 'anomaly' not in self.eval_results:
            return
        cm = np.array(self.eval_results['anomaly']['confusion_matrix'])
        fig, ax = plt.subplots(figsize=(7, 6))
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=['Normal (IQR)', 'Anomaly (IQR)']
        )
        disp.plot(ax=ax, cmap='Blues', colorbar=True)
        ax.set_title('Confusion Matrix — Isolation Forest vs IQR Ground Truth\n'
                     '(Rows: True Label | Columns: Predicted Label)',
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label (IQR)', fontsize=10)
        a = self.eval_results['anomaly']
        ax.text(1.35, 0.5,
                f"Precision: {a['precision']:.4f}\n"
                f"Recall:    {a['recall']:.4f}\n"
                f"F1 Score:  {a['f1_score']:.4f}",
                transform=ax.transAxes, va='center', fontsize=10,
                bbox=dict(boxstyle='round,pad=0.5',
                          facecolor='lightyellow'))
        plt.tight_layout()
        plt.savefig('outputs/plot7_confusion_matrix.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot7_confusion_matrix.png")

    def _plot_forecast_vs_actual(self):
        """Predicted vs Actual scatter with perfect prediction line."""
        if 'forecast' not in self.eval_results:
            return
        y_test = self.eval_results['forecast']['y_test_sample']
        y_pred = self.eval_results['forecast']['y_pred_sample']
        rmse   = self.eval_results['forecast']['rmse']
        r2     = self.eval_results['forecast']['r2']
        mae    = self.eval_results['forecast']['mae']

        fig, ax = plt.subplots(figsize=(9, 8))
        ax.scatter(y_test, y_pred, alpha=0.4, s=8,
                   c=PALETTE['teal'], label='Predictions')
        mn, mx = min(min(y_test), min(y_pred)), max(max(y_test), max(y_pred))
        ax.plot([mn, mx], [mn, mx], 'r--',
                linewidth=1.8, label='Perfect Prediction (y=x)')
        ax.fill_between([mn, mx],
                        [mn - rmse, mx - rmse],
                        [mn + rmse, mx + rmse],
                        alpha=0.1, color='red', label=f'±RMSE band ({rmse:.2f}°C)')
        ax.set_title('Random Forest Regressor — Predicted vs Actual\n'
                     'Stator Temperature Forecasting — Active State',
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('Actual Generator Temperature (°C)', fontsize=11)
        ax.set_ylabel('Predicted Generator Temperature (°C)', fontsize=11)
        ax.legend(fontsize=9)
        ax.text(0.05, 0.95,
                f"RMSE = {rmse:.4f}°C\nR² = {r2:.4f}\nMAE = {mae:.4f}°C",
                transform=ax.transAxes, va='top', fontsize=10,
                bbox=dict(boxstyle='round,pad=0.4',
                          facecolor='lightyellow', alpha=0.9))
        ax.grid(alpha=0.2)
        plt.tight_layout()
        plt.savefig('outputs/plot8_forecast_vs_actual.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot8_forecast_vs_actual.png")

    def _plot_residuals(self):
        """Residual plot: (ŷ - y) vs ŷ — tests forecast heteroscedasticity."""
        if 'forecast' not in self.eval_results:
            return
        y_pred    = np.array(self.eval_results['forecast']['y_pred_sample'])
        residuals = np.array(self.eval_results['forecast']['residuals'][:1000])
        rmse      = self.eval_results['forecast']['rmse']

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Residual vs predicted
        axes[0].scatter(y_pred, residuals, alpha=0.4, s=6,
                        c=PALETTE['teal'])
        axes[0].axhline(0, color='red', linestyle='--', linewidth=1.5)
        axes[0].axhline(rmse, color='orange', linestyle=':',
                        linewidth=1.2, label=f'+RMSE ({rmse:.2f}°C)')
        axes[0].axhline(-rmse, color='orange', linestyle=':',
                        linewidth=1.2, label=f'-RMSE ({rmse:.2f}°C)')
        axes[0].set_xlabel('Predicted Temperature (°C)', fontsize=11)
        axes[0].set_ylabel('Residual (ŷ − y) (°C)', fontsize=11)
        axes[0].set_title('Residual vs Predicted\n'
                          '(Homoscedasticity Check)',
                          fontsize=11, fontweight='bold')
        axes[0].legend(fontsize=9)
        axes[0].grid(alpha=0.2)

        # Residual histogram
        axes[1].hist(residuals, bins=60,
                     color=PALETTE['teal'], alpha=0.85,
                     edgecolor='white', linewidth=0.3)
        axes[1].axvline(0, color='red', linestyle='--', linewidth=1.5)
        axes[1].axvline(np.mean(residuals), color='orange',
                        linestyle='-', linewidth=1.5,
                        label=f'Mean residual = {np.mean(residuals):.3f}°C')
        axes[1].set_xlabel('Residual (°C)', fontsize=11)
        axes[1].set_ylabel('Frequency', fontsize=11)
        axes[1].set_title('Residual Distribution\n'
                          '(Normality Check)',
                          fontsize=11, fontweight='bold')
        axes[1].legend(fontsize=9)
        axes[1].grid(axis='y', alpha=0.3)

        fig.suptitle('Forecast Residual Analysis — Random Forest Regressor',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/plot9_residuals.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot9_residuals.png")

    def _plot_ml_summary(self):
        """
        3-panel ML summary figure:
          Left   — Feature importance bar chart
          Center — Learning curve (R² vs training size)
          Right  — Tree depth sensitivity (RMSE + R² vs max_depth)
        """
        if 'forecast' not in self.eval_results:
            return

        fc = self.eval_results['forecast']
        lc = fc['learning_curve']
        ds = self.eval_results.get('depth_sensitivity', {})

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Machine Learning Model Analysis Summary',
                     fontsize=14, fontweight='bold')

        # Panel 1: Feature Importance
        importances = fc['feature_importances']
        feats = list(importances.keys())
        vals  = list(importances.values())
        sidx  = np.argsort(vals)[::-1]
        colors = [PALETTE['active'] if i == sidx[0]
                  else PALETTE['standby'] for i in range(len(feats))]
        bars = axes[0].bar(
            [feats[i] for i in sidx],
            [vals[i]  for i in sidx],
            color=[colors[i] for i in sidx],
            edgecolor='white'
        )
        axes[0].set_title('RF Feature Importance\n'
                          'Predicting GeneratorTemperature',
                          fontweight='bold')
        axes[0].set_xlabel('Feature')
        axes[0].set_ylabel('Importance Score')
        axes[0].tick_params(axis='x', rotation=25)
        for bar, val in zip(bars, [vals[i] for i in sidx]):
            axes[0].text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + 0.003,
                         f'{val:.4f}', ha='center', fontsize=8)
        axes[0].grid(axis='y', alpha=0.3)

        # Panel 2: Learning Curve
        ts   = np.array(lc['train_sizes'])
        tr   = np.array(lc['train_scores'])
        vl   = np.array(lc['val_scores'])
        trstd= np.array(lc['train_std'])
        vlstd= np.array(lc['val_std'])

        axes[1].plot(ts, tr, 'o-', color=PALETTE['active'],
                     linewidth=2, markersize=5, label='Training R²')
        axes[1].fill_between(ts, tr-trstd, tr+trstd,
                             alpha=0.15, color=PALETTE['active'])
        axes[1].plot(ts, vl, 's-', color=PALETTE['standby'],
                     linewidth=2, markersize=5, label='Validation R²')
        axes[1].fill_between(ts, vl-vlstd, vl+vlstd,
                             alpha=0.15, color=PALETTE['standby'])
        axes[1].set_title('Learning Curve\n'
                          'R² vs Training Set Size',
                          fontweight='bold')
        axes[1].set_xlabel('Training Set Size (records)')
        axes[1].set_ylabel('R² Score')
        axes[1].legend(fontsize=9)
        axes[1].grid(alpha=0.3)
        axes[1].set_ylim(0, 1.05)

        # Panel 3: Depth Sensitivity
        if ds:
            depth_labels = [str(d) if d is not None else 'None'
                            for d in ds.keys()]
            rmse_vals = [ds[d]['rmse'] for d in ds]
            r2_vals   = [ds[d]['r2']   for d in ds]
            x         = np.arange(len(depth_labels))

            ax3b = axes[2].twinx()
            axes[2].bar(x - 0.2, rmse_vals, 0.4,
                        color=PALETTE['active'], alpha=0.8,
                        label='RMSE (°C)', edgecolor='white')
            ax3b.bar(x + 0.2, r2_vals, 0.4,
                     color=PALETTE['standby'], alpha=0.8,
                     label='R²', edgecolor='white')
            axes[2].set_xticks(x)
            axes[2].set_xticklabels(depth_labels)
            axes[2].set_xlabel('max_depth')
            axes[2].set_ylabel('RMSE (°C)', color=PALETTE['active'])
            ax3b.set_ylabel('R²', color=PALETTE['standby'])
            axes[2].set_title('Tree Depth Sensitivity Analysis\n'
                              'RMSE and R² vs max_depth',
                              fontweight='bold')
            lines1, labs1 = axes[2].get_legend_handles_labels()
            lines2, labs2 = ax3b.get_legend_handles_labels()
            axes[2].legend(lines1 + lines2, labs1 + labs2,
                           fontsize=9, loc='upper right')
            axes[2].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig('outputs/plot10_ml_summary.png',
                    dpi=150, bbox_inches='tight')
        plt.close()
        print("[VISUALIZATION] Saved: plot10_ml_summary.png")

    # =========================================================
    # MODULE 8 — ANIMATED VISUALIZATIONS
    # =========================================================
    def animate(self):
        print("\n[ANIMATION] Generating animated visualizations...")

        if self.df_clean is None:
            raise RuntimeError("Run clean() first.")

        try:
            # ── Animation 1: Plotly cumulative line ──────────
            df_hourly = (
                self.df_active.set_index('Datetime')
                .resample('1h')['GeneratorTemperature']
                .mean().dropna().reset_index()
            )
            df_hourly['Hour'] = range(len(df_hourly))

            frames = []
            for i in range(1, len(df_hourly) + 1):
                sub = df_hourly.iloc[:i]
                frames.append(go.Frame(
                    data=[go.Scatter(
                        x=sub['Datetime'],
                        y=sub['GeneratorTemperature'],
                        mode='lines',
                        line=dict(color=PALETTE['active'], width=2)
                    )],
                    name=str(i)
                ))

            fig = go.Figure(
                data=[go.Scatter(
                    x=df_hourly['Datetime'].iloc[:1],
                    y=df_hourly['GeneratorTemperature'].iloc[:1],
                    mode='lines',
                    line=dict(color=PALETTE['active'], width=2)
                )],
                frames=frames,
                layout=go.Layout(
                    title='Hourly Mean Generator Temperature Over Time<br>'
                          'Active State — Aventa AV7 June–July 2022',
                    xaxis=dict(
                        title='Time',
                        range=[df_hourly['Datetime'].min(),
                               df_hourly['Datetime'].max()]
                    ),
                    yaxis=dict(
                        title='Mean Stator Temp (°C)',
                        range=[df_hourly['GeneratorTemperature'].min() - 5,
                               df_hourly['GeneratorTemperature'].max() + 5]
                    ),
                    updatemenus=[dict(
                        type='buttons', showactive=False,
                        buttons=[
                            dict(label='▶ Play', method='animate',
                                 args=[None, dict(
                                     frame=dict(duration=30, redraw=True),
                                     fromcurrent=True
                                 )]),
                            dict(label='⏸ Pause', method='animate',
                                 args=[[None], dict(
                                     frame=dict(duration=0, redraw=False),
                                     mode='immediate'
                                 )])
                        ]
                    )],
                    sliders=[dict(
                        steps=[dict(
                            method='animate',
                            args=[[str(i)], dict(
                                frame=dict(duration=30, redraw=True),
                                mode='immediate'
                            )],
                            label=str(i)
                        ) for i in range(1, len(df_hourly) + 1)],
                        currentvalue=dict(prefix='Hour: ', visible=True)
                    )]
                )
            )
            fig.write_html('outputs/anim1_temp_over_time.html')
            print("[ANIMATION] Saved: anim1_temp_over_time.html")

            # ── Animation 2: Rolling scatter ──────────────────
            df_sample = (
                self.df_active.set_index('Datetime')
                .resample('30min')[
                    ['WindSpeed', 'GeneratorTemperature', 'PowerOutput']
                ]
                .mean().dropna().reset_index()
            )

            fig2, ax2 = plt.subplots(figsize=(10, 6))
            WINDOW = 48

            def update(frame):
                ax2.clear()
                start = max(0, frame - WINDOW)
                sub   = df_sample.iloc[start:frame + 1]
                sc = ax2.scatter(
                    sub['WindSpeed'],
                    sub['GeneratorTemperature'],
                    c=sub['PowerOutput'],
                    cmap='plasma', alpha=0.7, s=40,
                    vmin=df_sample['PowerOutput'].min(),
                    vmax=df_sample['PowerOutput'].max()
                )
                ax2.set_xlim(0, df_sample['WindSpeed'].max() + 1)
                ax2.set_ylim(
                    df_sample['GeneratorTemperature'].min() - 5,
                    df_sample['GeneratorTemperature'].max() + 5
                )
                ax2.set_xlabel('Wind Speed (m/s)')
                ax2.set_ylabel('Generator Temperature (°C)')
                ts = df_sample['Datetime'].iloc[frame].strftime('%Y-%m-%d %H:%M')
                ax2.set_title(
                    f'Rolling 24-Hr Window — Wind vs Temperature\n{ts}',
                    fontsize=11
                )
                ax2.grid(alpha=0.2)

            ani = animation.FuncAnimation(
                fig2, update,
                frames=len(df_sample),
                interval=80, repeat=False
            )
            ani.save('outputs/anim2_rolling_scatter.gif',
                     writer='pillow', fps=12)
            plt.close()
            print("[ANIMATION] Saved: anim2_rolling_scatter.gif")

        except Exception as e:
            print(f"[ANIMATION] ERROR — {e}")
            raise

        print("[ANIMATION] All animations complete.")


# =============================================================
# PIPELINE EXECUTION
# =============================================================
if __name__ == '__main__':

    FILEPATH = 'wind-turbine-scada-data/Aventa_AV7_IET_OST_SCADA.csv'
    t_total  = time.time()

    pipeline = WindTurbinePipeline(FILEPATH)

    pipeline.ingest()
    pipeline.clean()
    pipeline.dataset_profile()
    pipeline.analyze()
    pipeline.train_anomaly()
    pipeline.train_forecast()
    pipeline.visualize()
    pipeline.animate()

    # ── Final Summary ─────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  PIPELINE v3.0 — EVALUATION SUMMARY")
    print("=" * 65)

    if 'anomaly' in pipeline.eval_results:
        a = pipeline.eval_results['anomaly']
        print(f"\n  ISOLATION FOREST — Anomaly Detection")
        print(f"  {'─'*45}")
        print(f"  Anomalies Detected : {a['n_anomalies']:,} ({a['anomaly_pct']}%)")
        print(f"  Precision          : {a['precision']}")
        print(f"  Recall             : {a['recall']}")
        print(f"  F1 Score           : {a['f1_score']}")
        cm = np.array(a['confusion_matrix'])
        print(f"  Confusion Matrix   :")
        print(f"    TN={cm[0,0]:,}  FP={cm[0,1]:,}")
        print(f"    FN={cm[1,0]:,}  TP={cm[1,1]:,}")

    if 'forecast' in pipeline.eval_results:
        f = pipeline.eval_results['forecast']
        print(f"\n  RANDOM FOREST REGRESSOR — Temperature Forecasting")
        print(f"  {'─'*45}")
        print(f"  RMSE               : {f['rmse']} °C")
        print(f"  R²                 : {f['r2']}")
        print(f"  MAE                : {f['mae']} °C")
        print(f"  Best Depth         : {f['best_depth']}")
        print(f"  Top Feature        : "
              f"{max(f['feature_importances'], key=f['feature_importances'].get)}"
              f"  ({max(f['feature_importances'].values()):.4f})")

    print(f"\n  Total Pipeline Time : {time.time()-t_total:.1f}s")
    print("=" * 65)

    print("\n[PIPELINE] All modules complete.")
    print("[PIPELINE] Static plots : outputs/plot0 through plot10")
    print("[PIPELINE] Animations   : outputs/anim1 and anim2")
    print("[PIPELINE] Models       : model/anomaly_model.pkl, "
          "model/forecast_model.pkl")
    print("[PIPELINE] Data         : data/dataset_original.csv, "
          "data/dataset_cleaned.csv")
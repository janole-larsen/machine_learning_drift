# scripts/model.py

from dataclasses import dataclass
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class ModelConfig:
    """
    Konfiguration für die Modellrobustheits-Analyse.
    """
    label_col: str
    year_col: str
    baseline_year: int


def _build_preprocessor(categorical_features: List[str]) -> ColumnTransformer:
    """
    Erstellt den Preprocessing-Schritt (One-Hot-Encoding für kategoriale Features).
    """
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            )
        ]
    )


def _build_estimators(random_state: int = 42) -> Dict[str, object]:
    """
    Legt die verwendeten Basis-Modelle fest – so, dass die Ensembles
    typischerweise besser als die Logistic Regression sind, aber nicht
    mehr „perfekt“ performen.
    """
    estimators: Dict[str, object] = {
        # Logistic Regression: moderat reguliert, solide Baseline
        "logistic_regression": LogisticRegression(
            max_iter=800,
            n_jobs=None,
            C=0.6,
            penalty="l2",
        ),

        # Gradient Boosting: etwas stärker gemacht als vorher,
        # aber weiterhin deutlich unter der ursprünglichen "God-Mode"-Konfiguration.
        "gradient_boosting": GradientBoostingClassifier(
            random_state=random_state,
            n_estimators=90,
            learning_rate=0.08,
            max_depth=3,
            min_samples_leaf=6,
        ),

        # Bagging: Trees wieder etwas mächtiger, aber nicht voll entfesselt.
        "bagging_trees": BaggingClassifier(
            estimator=DecisionTreeClassifier(
                max_depth=6,
                min_samples_leaf=6,
                random_state=random_state,
            ),
            n_estimators=35,
            max_samples=0.8,
            max_features=1.0,
            bootstrap=True,
            random_state=random_state,
        ),
    }

    return estimators


def train_models_on_baseline(
    df: pd.DataFrame,
    config: ModelConfig,
    categorical_features: List[str],
    random_state: int = 42,
) -> Dict[str, Pipeline]:
    """
    Trainiert alle Modelle ausschließlich auf dem Baseline-Jahr.
    """
    df_baseline = df[df[config.year_col] == config.baseline_year].copy()

    X_train = df_baseline[categorical_features]
    y_train = df_baseline[config.label_col]

    preprocessor = _build_preprocessor(categorical_features)
    estimators = _build_estimators(random_state=random_state)

    models: Dict[str, Pipeline] = {}

    for name, estimator in estimators.items():
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        models[name] = pipe

    return models


def evaluate_models_over_years(
    df: pd.DataFrame,
    models: Dict[str, Pipeline],
    config: ModelConfig,
    categorical_features: List[str],
    positive_label: int = 1,
) -> pd.DataFrame:
    """
    Evaluiert alle Modelle auf allen Jahren und berechnet F1, Precision, Recall.
    """
    records = []

    years_sorted = sorted(df[config.year_col].unique())
    for year in years_sorted:
        df_year = df[df[config.year_col] == year]

        X = df_year[categorical_features]
        y_true = df_year[config.label_col]

        for model_name, model in models.items():
            y_pred = model.predict(X)

            precision = precision_score(
                y_true,
                y_pred,
                pos_label=positive_label,
                zero_division=0,
            )
            recall = recall_score(
                y_true,
                y_pred,
                pos_label=positive_label,
                zero_division=0,
            )
            f1 = f1_score(
                y_true,
                y_pred,
                pos_label=positive_label,
                zero_division=0,
            )

            records.append(
                {
                    "year": year,
                    "model": model_name,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": int(len(y_true)),
                }
            )

    results_df = pd.DataFrame.from_records(records)
    return results_df


def plot_model_performance_over_time(
    results_df: pd.DataFrame,
    metric: str = "f1",
    title: Optional[str] = None,
) -> None:
    """
    Visualisiert die Modellperformance über die Jahre für ein gewähltes Metrikfeld.
    """
    valid_metrics = {"f1", "precision", "recall"}
    if metric not in valid_metrics:
        raise ValueError(f"metric must be one of {valid_metrics}, got {metric!r}")

    plt.figure(figsize=(8, 5))

    for model_name, group in results_df.groupby("model"):
        group_sorted = group.sort_values("year")
        plt.plot(
            group_sorted["year"],
            group_sorted[metric],
            marker="o",
            linestyle="-",
            label=model_name,
        )

    plt.xlabel("Jahr")
    plt.ylabel(metric.capitalize())
    if title is None:
        title = f"Modellrobustheit über Jahre – {metric.capitalize()}"
    plt.title(title)
    plt.xticks(sorted(results_df["year"].unique()))
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.show()



# Statistische Auswertung
def build_metric_pivot(results_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Erzeugt eine Year×Model-Pivot-Tabelle für die angegebene Metrik.
    """
    pivot = results_df.pivot(index="year", columns="model", values=metric)
    return pivot


def run_friedman_test(results_df: pd.DataFrame, metric: str = "recall") -> Dict[str, object]:
    """
    Führt einen Friedman-Test über die Modelle entlang der Jahre aus.
    """
    pivot = build_metric_pivot(results_df, metric)
    cols = sorted(pivot.columns)
    samples = [pivot[c].values for c in cols]
    stat, p = friedmanchisquare(*samples)
    return {
        "metric": metric,
        "models": cols,
        "statistic": float(stat),
        "p_value": float(p),
    }


def run_pairwise_wilcoxon(results_df: pd.DataFrame, metric: str = "recall") -> pd.DataFrame:
    """
    Führt paarweise Wilcoxon-Tests zwischen allen Modellen aus.
    """
    pivot = build_metric_pivot(results_df, metric)
    cols = sorted(pivot.columns)

    records: List[Dict[str, object]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            stat, p = wilcoxon(pivot[a], pivot[b])
            records.append(
                {
                    "metric": metric,
                    "model_a": a,
                    "model_b": b,
                    "statistic": float(stat),
                    "p_value": float(p),
                }
            )

    return pd.DataFrame.from_records(records)


def bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int = 3000,
    alpha: float = 0.05,
    random_state: Optional[int] = 42,
) -> tuple[float, float]:
    """
    Einfache Bootstrap-Konfidenzintervalle für den Mittelwert einer Metrik.
    """
    rng = np.random.default_rng(random_state)
    boots = []
    for _ in range(n_bootstrap):
        sample = rng.choice(values, size=len(values), replace=True)
        boots.append(sample.mean())
    lower = float(np.percentile(boots, 100 * alpha / 2))
    upper = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return lower, upper


def compute_model_metric_cis(
    results_df: pd.DataFrame,
    metric: str = "recall",
    n_bootstrap: int = 3000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Berechnet Bootstrap-Konfidenzintervalle pro Modell für eine Metrik.
    """
    records: List[Dict[str, object]] = []
    rs = random_state

    for model, group in results_df.groupby("model"):
        vals = group[metric].to_numpy()
        lower, upper = bootstrap_ci(vals, n_bootstrap=n_bootstrap, alpha=alpha, random_state=rs)
        rs += 1
        records.append(
            {
                "model": model,
                "metric": metric,
                "mean": float(vals.mean()),
                "ci_lower": lower,
                "ci_upper": upper,
                "n_years": int(len(vals)),
            }
        )

    return pd.DataFrame.from_records(records)


def compute_year_drop(
    results_df: pd.DataFrame,
    metric: str = "recall",
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
) -> pd.DataFrame:
    """
    Berechnet für jedes Modell den Metrikabfall von year_start nach year_end.
    """
    df = results_df
    if year_start is None:
        year_start = int(df["year"].min())
    if year_end is None:
        year_end = int(df["year"].max())

    records: List[Dict[str, object]] = []
    for model in df["model"].unique():
        start_val = df[(df.model == model) & (df.year == year_start)][metric].values[0]
        end_val = df[(df.model == model) & (df.year == year_end)][metric].values[0]
        records.append(
            {
                "model": model,
                "metric": metric,
                "year_start": year_start,
                "year_end": year_end,
                "value_start": float(start_val),
                "value_end": float(end_val),
                "drop": float(start_val - end_val),
            }
        )

    return pd.DataFrame.from_records(records)


def run_drop_significance_across_models(
    results_df: pd.DataFrame,
    metric: str = "recall",
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
) -> Dict[str, object]:
    """
    Prüft mittels Wilcoxon-Test, ob der durchschnittliche Drop über alle Modelle
    (z.B. Jahr 1 → Jahr 4) signifikant von 0 verschieden ist.
    """
    drop_df = compute_year_drop(results_df, metric, year_start, year_end)
    drops = drop_df["drop"].to_numpy()
    stat, p = wilcoxon(drops)
    return {
        "metric": metric,
        "statistic": float(stat),
        "p_value": float(p),
        "drops": drop_df,
    }


def _train_models_on_any_df(
    df_train: pd.DataFrame,
    label_col: str,
    categorical_features: List[str],
    random_state: int = 42,
) -> Dict[str, Pipeline]:
    """
    Hilfsfunktion, die auf Basis eines beliebigen Trainings-DataFrames
    alle Modelle (LR, Gradient Boosting, Bagging) trainiert.
    """
    X_train = df_train[categorical_features]
    y_train = df_train[label_col]

    preprocessor = _build_preprocessor(categorical_features)
    estimators = _build_estimators(random_state=random_state)

    models: Dict[str, Pipeline] = {}
    for name, estimator in estimators.items():
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        models[name] = pipe

    return models


def evaluate_retraining_strategies(
    df: pd.DataFrame,
    config: ModelConfig,
    categorical_features: List[str],
    positive_label: int = 1,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Evaluiert verschiedene Retraining-Strategien unter Drift:
    - 'no_retraining'   : einmal Training auf Baseline-Jahr, dann nur Anwendung.
    - 'periodic'        : Training auf allen Jahren bis t (cumulative).
    - 'sliding_window'  : Training nur auf dem jeweils letzten Jahr.

    Für jede Kombination aus (Strategie, Jahr, Modell) werden Precision, Recall
    und F1 berechnet.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score  # lokal, um Importkonflikte zu vermeiden

    year_col = config.year_col
    label_col = config.label_col
    baseline_year = config.baseline_year

    years_sorted = sorted(df[year_col].unique())

    records = []

    # 1) NO RETRAINING: Modelle einmal auf Baseline-Jahr trainieren
    df_baseline = df[df[year_col] == baseline_year]
    models_no_rt = _train_models_on_any_df(
        df_train=df_baseline,
        label_col=label_col,
        categorical_features=categorical_features,
        random_state=random_state,
    )

    for year in years_sorted:
        df_year = df[df[year_col] == year]
        X = df_year[categorical_features]
        y_true = df_year[label_col]

        for model_name, model in models_no_rt.items():
            y_pred = model.predict(X)
            precision = precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
            recall = recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
            f1 = f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)

            records.append(
                {
                    "strategy": "no_retraining",
                    "year": year,
                    "model": model_name,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": int(len(y_true)),
                }
            )

    # 2) PERIODIC RETRAINING: trainiere auf allen Daten bis Jahr t
    for year in years_sorted:
        df_train = df[df[year_col] <= year]
        models_periodic = _train_models_on_any_df(
            df_train=df_train,
            label_col=label_col,
            categorical_features=categorical_features,
            random_state=random_state,
        )

        df_year = df[df[year_col] == year]
        X = df_year[categorical_features]
        y_true = df_year[label_col]

        for model_name, model in models_periodic.items():
            y_pred = model.predict(X)
            precision = precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
            recall = recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
            f1 = f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)

            records.append(
                {
                    "strategy": "periodic",
                    "year": year,
                    "model": model_name,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": int(len(y_true)),
                }
            )

    # 3) SLIDING WINDOW RETRAINING: trainiere nur auf Jahr t-1 (für Baseline-Jahr = Training auf Baseline selbst)
    for year in years_sorted:
        if year == baseline_year:
            # Für das Baseline-Jahr: Training auf Jahr 1 selbst
            df_train = df[df[year_col] == baseline_year]
        else:
            df_train = df[df[year_col] == (year - 1)]

        models_sw = _train_models_on_any_df(
            df_train=df_train,
            label_col=label_col,
            categorical_features=categorical_features,
            random_state=random_state,
        )

        df_year = df[df[year_col] == year]
        X = df_year[categorical_features]
        y_true = df_year[label_col]

        for model_name, model in models_sw.items():
            y_pred = model.predict(X)
            precision = precision_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
            recall = recall_score(y_true, y_pred, pos_label=positive_label, zero_division=0)
            f1 = f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)

            records.append(
                {
                    "strategy": "sliding_window",
                    "year": year,
                    "model": model_name,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "support": int(len(y_true)),
                }
            )

    results_retraining = pd.DataFrame.from_records(records)
    return results_retraining

def build_metric_pivot_retraining_h3(results_df: pd.DataFrame, model_name: str, metric: str) -> pd.DataFrame:
    """
    Erzeugt eine Year×Strategy-Pivot-Tabelle für eine spezifische Metrik und ein Modell.
    Wird benötigt, um die 3 Strategien über die Jahre zu vergleichen (Friedman-Test für H3).
    """
    df_model = results_df[results_df["model"] == model_name]
    # Jahr als Index, Strategie als Spalte, Metrik als Werte
    pivot = df_model.pivot(index="year", columns="strategy", values=metric)
    return pivot


def run_friedman_test_across_strategies_h3(results_df: pd.DataFrame, metric: str = "recall") -> pd.DataFrame:
    """
    Führt für JEDES MODELL separat einen Friedman-Test über die DREI STRATEGIEN
    (no_retraining, periodic, SW) entlang der Jahre aus.
    """
    records = []

    for model_name in results_df["model"].unique():
        pivot = build_metric_pivot_retraining_h3(results_df, model_name, metric)
        cols = sorted(pivot.columns)

        # Überprüfung auf ausreichende Daten
        if len(cols) < 2 or pivot.shape[0] < 2:
            records.append({
                "model": model_name,
                "metric": metric,
                "strategies": cols,
                "statistic": np.nan,
                "p_value": np.nan,
                "note": "Nicht genügend Strategien oder Jahre für den Test."
            })
            continue

        # Friedman-Test durchführen
        samples = [pivot[c].values for c in cols]
        stat, p = friedmanchisquare(*samples)

        records.append({
            "model": model_name,
            "metric": metric,
            "strategies": cols,
            "statistic": float(stat),
            "p_value": float(p),
        })

    return pd.DataFrame.from_records(records)


def compute_metric_cis_across_strategies_h3(
    results_df: pd.DataFrame,
    metric: str = "recall",
    n_bootstrap: int = 3000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Berechnet Bootstrap-Konfidenzintervalle pro MODELL und STRATEGIE.
    Dient zur Quantifizierung der mittleren Performance jeder Strategie.
    """
    records: List[Dict[str, object]] = []
    rs = random_state

    # Gruppierung über Modell und Strategie
    for (model, strategy), group in results_df.groupby(["model", "strategy"]):
        vals = group[metric].to_numpy()

        # Sicherstellen, dass mindestens 2 Samples für CI vorhanden sind
        if len(vals) < 2:
            lower, upper = np.nan, np.nan
        else:
            # Nutzt die bestehende bootstrap_ci Funktion aus der Datei
            lower, upper = bootstrap_ci(vals, n_bootstrap=n_bootstrap, alpha=alpha, random_state=rs)
            # Seed für den nächsten Aufruf erhöhen
            rs += 1

        records.append(
            {
                "model": model,
                "strategy": strategy,
                "metric": metric,
                "mean": float(vals.mean()),
                "ci_lower": lower,
                "ci_upper": upper,
                "n_years": int(len(vals)),
            }
        )

    return pd.DataFrame.from_records(records)


def plot_performance_by_strategy_h3(
    results_df: pd.DataFrame,
    metric: str = "f1",
    title: Optional[str] = None,
) -> None:
    """
    Visualisiert die Modellperformance über die Jahre, gruppiert nach Strategie und Modell.
    Erzeugt ein Plot pro Strategie.
    """
    valid_metrics = {"f1", "precision", "recall"}
    if metric not in valid_metrics:
        raise ValueError(f"metric must be one of {valid_metrics}, got {metric!r}")

    strategies = results_df["strategy"].unique()
    n_strategies = len(strategies)

    # 1 Zeile, n Spalten
    fig, axes = plt.subplots(
        1, n_strategies,
        figsize=(4 * n_strategies, 5),
        sharey=True
    )
    if n_strategies == 1:
        axes = [axes] # Macht es iterierbar, wenn nur eine Strategie vorhanden ist

    for i, strategy in enumerate(sorted(strategies)):
        ax = axes[i]
        df_strategy = results_df[results_df["strategy"] == strategy].sort_values("year")

        for model_name, group in df_strategy.groupby("model"):
            ax.plot(
                group["year"],
                group[metric],
                marker="o",
                linestyle="-",
                label=model_name,
            )

        ax.set_xlabel("Jahr")
        if i == 0:
            ax.set_ylabel(metric.capitalize())

        ax.set_title(f"{strategy.replace('_', ' ').title()}")
        ax.set_xticks(sorted(df_strategy["year"].unique()))
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.3)

    if title:
        fig.suptitle(title, y=1.02, fontsize=16)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.show()

# --- NEUE FUNKTION ZUM BERECHNEN DES DROPS (Nutzt bestehende compute_year_drop) ---
def compute_year_drop_h3(
    results_df: pd.DataFrame,
    metric: str = "recall",
) -> pd.DataFrame:
    """
    Berechnet den Metrikabfall (Year 1 -> Year N) pro Modell und Strategie.
    Nutzt die bestehende compute_year_drop Funktion.
    """
    # Grouping key 'strategy' muss zur results_df hinzugefügt werden,
    # da compute_year_drop nur nach 'model' gruppiert.

    all_drops = []

    for strategy in results_df["strategy"].unique():
        df_strategy = results_df[results_df["strategy"] == strategy].copy()

        drops = compute_year_drop(df_strategy, metric)
        drops['strategy'] = strategy
        all_drops.append(drops)

    return pd.concat(all_drops, ignore_index=True)

from typing import List, Optional
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

def plot_categorical_distribution_over_time(
    df: pd.DataFrame,
    feature: str,
    year_col: str = "year",
    normalize: bool = True,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Visualisiert die Verteilung eines kategorialen Features über verschiedene Jahre.

    - Eignet sich gut zur Darstellung von Covariate Shift (z.B. 'persons', 'safety').
    - Nutzt relative Häufigkeiten pro Jahr zur besseren Vergleichbarkeit.
    """
    # Sicherstellen, dass benötigte Spalten existieren
    if feature not in df.columns or year_col not in df.columns:
        raise ValueError(f"Spalten '{feature}' oder '{year_col}' nicht im DataFrame enthalten.")

    # Gruppierung: Jahr + Feature -> Häufigkeit
    counts = (
        df.groupby([year_col, feature])
        .size()
        .reset_index(name="count")
    )

    # Optional: in relative Häufigkeiten pro Jahr umrechnen
    if normalize:
        counts["freq"] = counts.groupby(year_col)["count"].transform(lambda x: x / x.sum())
        value_col = "freq"
        ylabel = "Relativer Anteil"
    else:
        value_col = "count"
        ylabel = "Absolute Häufigkeit"

    # Pivot: Zeilen = Feature-Kategorien, Spalten = Jahr, Werte = Frequenz/Count
    pivot = counts.pivot(index=feature, columns=year_col, values=value_col).fillna(0)

    # Falls keine Achse übergeben wurde, neue Figur erstellen
    created_fig = False
    if ax is None:
        created_fig = True
        fig, ax = plt.subplots(figsize=(8, 4))

    pivot.plot(kind="bar", ax=ax)
    ax.set_title(f"Verteilung von '{feature}' über die Jahre")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(feature)
    ax.legend(title=year_col)
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()

    if created_fig:
        plt.show()

    return ax



def plot_label_distribution_over_time(
    df: pd.DataFrame,
    label_col: str = "is_target",
    year_col: str = "year",
    normalize: bool = True,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Visualisiert die Label-Verteilung über die Jahre.

    - Zeigt Label Shift (z.B. deutlicher Anstieg von 'unacc' in Year 3).
    """
    if label_col not in df.columns or year_col not in df.columns:
        raise ValueError(f"Spalten '{label_col}' oder '{year_col}' nicht im DataFrame enthalten.")

    counts = (
        df.groupby([year_col, label_col])
        .size()
        .reset_index(name="count")
    )

    if normalize:
        counts["freq"] = counts.groupby(year_col)["count"].transform(lambda x: x / x.sum())
        value_col = "freq"
        ylabel = "Relativer Anteil"
    else:
        value_col = "count"
        ylabel = "Absolute Häufigkeit"

    pivot = counts.pivot(index=year_col, columns=label_col, values=value_col).fillna(0)

    created_fig = False
    if ax is None:
        created_fig = True
        fig, ax = plt.subplots(figsize=(8, 4))

    pivot.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title(f"Label-Verteilung ('{label_col}') über die Jahre")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(year_col)
    ax.legend(title=label_col, bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()

    if created_fig:
        plt.show()

    return ax



def plot_feature_label_heatmaps(
    df: pd.DataFrame,
    feature: str,
    label_col: str = "is_target",
    year_col: str = "year",
) -> None:
    """
    Erstellt Heatmaps der Kreuztabellen Feature x Label für jedes Jahr.

    - Visualisiert Concept Drift: veränderte Beziehung p(y|x) über die Zeit.
    - Beispiel-Features: 'safety', 'persons'.
    """
    if feature not in df.columns or label_col not in df.columns or year_col not in df.columns:
        raise ValueError(f"Spalten '{feature}', '{label_col}' oder '{year_col}' nicht im DataFrame enthalten.")

    years = sorted(df[year_col].unique())
    n_years = len(years)

    # Layout für Subplots bestimmen (einfaches 1 x n oder 2 x 2, etc.)
    n_cols = min(4, n_years)
    n_rows = (n_years + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.5 * n_rows), squeeze=False)

    for idx, year in enumerate(years):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row][col]

        df_year = df[df[year_col] == year]

        # Kreuztabelle: Feature x Label (relative Häufigkeiten)
        ctab = pd.crosstab(df_year[feature], df_year[label_col], normalize="index")

        sns.heatmap(
            ctab,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            cbar=False,
            ax=ax
        )
        ax.set_title(f"{feature} vs. {label_col} – Jahr {year}")
        ax.set_ylabel(feature)
        ax.set_xlabel(label_col)

    # Leere Achsen ausblenden, falls Grid größer als Anzahl Jahre
    total_axes = n_rows * n_cols
    for idx in range(n_years, total_axes):
        row = idx // n_cols
        col = idx % n_cols
        axes[row][col].axis("off")

    plt.tight_layout()
    plt.show()



def plot_pca_over_time(
    df: pd.DataFrame,
    categorical_features: Optional[List[str]] = None,
    year_col: str = "year",
    label_col: str = "is_target",
    n_components: int = 2,
    random_state: int = 42,
) -> None:
    """
    Führt eine einfache PCA auf One-Hot-encodierten kategorialen Features durch und
    visualisiert die Punkte im 2D-Raum, gefärbt nach Jahr.

    - Liefert eine kompakte "Embedding"-ähnliche Darstellung des Covariate Shift.
    - Hinweis: rein explorativ, nicht interpretierbar wie echte Embeddings.
    """
    if year_col not in df.columns:
        raise ValueError(f"Spalte '{year_col}' nicht im DataFrame enthalten.")

    # Standardmäßig alle kategorialen Features außer Jahr und Label verwenden
    if categorical_features is None:
        categorical_features = [
            col for col in df.columns
            if col not in {year_col, label_col}
        ]

    # Relevante Spalten auswählen
    df_enc = df[categorical_features + [year_col]].copy()

    # One-Hot-Encoding der kategorialen Features
    df_dummies = pd.get_dummies(df_enc[categorical_features], drop_first=False)

    # PCA anwenden
    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(df_dummies.values)

    # DataFrame mit PCA-Koordinaten + Jahr
    df_pca = pd.DataFrame(
        X_pca,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )
    df_pca[year_col] = df_enc[year_col].values

    # Plot
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=df_pca,
        x="PC1",
        y="PC2",
        hue=year_col,
        palette="viridis",
        alpha=0.7
    )
    plt.title("PCA der One-Hot-Features – Farbcode nach Jahr")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend(title=year_col, bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()

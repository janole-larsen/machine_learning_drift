import pandas as pd
import numpy as np

def make_covariate_shift(df, target_persons_more=0.6, random_state=0):
    N = len(df)
    more = df[df["persons"] == "more"]
    not_more = df[df["persons"] != "more"]

    n_more = int(N * target_persons_more)
    n_not_more = N - n_more

    df_more = more.sample(n=n_more, replace=True, random_state=random_state)
    df_not_more = not_more.sample(n=n_not_more, replace=True, random_state=random_state+1)

    df_cov = pd.concat([df_more, df_not_more], axis=0).sample(frac=1, random_state=random_state+2).reset_index(drop=True)
    return df_cov

def make_label_shift(df, target_dist, random_state=10):
    """
    target_dist: dict, z.B. {"unacc": 0.8, "acc": 0.12, "good": 0.04, "vgood": 0.04}
    """
    N = len(df)
    parts = []
    for cls, p in target_dist.items():
        group = df[df["class"] == cls]
        n = int(N * p)
        parts.append(group.sample(n=n, replace=True, random_state=random_state))
        random_state += 1

    df_label = pd.concat(parts, axis=0).sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df_label

def relabel_concept_drift(row):
    # Sicherheit wird stärker gewichtet:
    # high -> Aufwertung, low -> Abwertung
    if row["safety"] == "high":
        if row["class"] == "acc":
            return "good"
        elif row["class"] == "good":
            return "vgood"
    if row["safety"] == "low" and row["class"] != "unacc":
        return "unacc"
    return row["class"]

def apply_concept_drift(df):
    df_cd = df.copy()

    # Kopie der Zielvariable
    new_class = df_cd["class"].copy()

    # 1) Aufwertung bei hoher Sicherheit
    mask_high = df_cd["safety"] == "high"
    new_class = new_class.mask(mask_high & (df_cd["class"] == "acc"), "good")
    new_class = new_class.mask(mask_high & (df_cd["class"] == "good"), "vgood")

    # 2) Abwertung bei niedriger Sicherheit
    mask_low = df_cd["safety"] == "low"
    new_class = new_class.mask(mask_low & (df_cd["class"] != "unacc"), "unacc")

    # Ergebnis zurückschreiben
    df_cd["class"] = new_class
    return df_cd

def inject_label_noise(df, label_col="class", noise_rate=0.15, random_state=0):
    """
    Flipped ~x% der Labels zufällig auf alternative Werte.
    """
    df_noisy = df.copy()
    rng = np.random.default_rng(random_state)

    mask = rng.random(len(df_noisy)) < noise_rate
    unique_labels = df_noisy[label_col].unique()

    df_noisy.loc[mask, label_col] = rng.choice(unique_labels, size=mask.sum())
    return df_noisy
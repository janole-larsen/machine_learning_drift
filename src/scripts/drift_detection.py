import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency



# Verteilungsberechnung
def compute_category_distribution(df, feature, year_col, year):
    subset = df.loc[df[year_col] == year, feature]
    return subset.value_counts(normalize=True)



# PSI Berechnung
def compute_psi_between_distributions(dist_ref, dist_comp, eps=1e-6):
    all_cats = dist_ref.index.union(dist_comp.index)
    p = dist_ref.reindex(all_cats).fillna(0.0).clip(lower=eps)
    q = dist_comp.reindex(all_cats).fillna(0.0).clip(lower=eps)
    psi = ((p - q) * np.log(p / q)).sum()
    return float(psi)


def compute_psi_over_years_for_features(df, features, year_col, baseline_year, eps=1e-6):
    results = []
    years = sorted(df[year_col].unique())
    years_comp = [y for y in years if y != baseline_year]

    for feature in features:
        dist_ref = compute_category_distribution(df, feature, year_col, baseline_year)
        n_ref = len(df[df[year_col] == baseline_year])

        for y in years_comp:
            dist_comp = compute_category_distribution(df, feature, year_col, y)
            n_comp = len(df[df[year_col] == y])
            psi = compute_psi_between_distributions(dist_ref, dist_comp, eps)

            results.append({
                "feature": feature,
                "year_ref": baseline_year,
                "year_comp": y,
                "psi": psi,
                "n_ref": n_ref,
                "n_comp": n_comp,
            })

    return pd.DataFrame(results)



# Chi² Tests
def chi2_feature_vs_year_global(df, feature, year_col):
    contingency = pd.crosstab(df[feature], df[year_col])
    chi2, p, dof, _ = chi2_contingency(contingency)
    return {
        "feature": feature,
        "chi2": chi2,
        "dof": dof,
        "p_value": p,
        "n_total": contingency.values.sum(),
    }


def chi2_feature_vs_year_pairwise(df, feature, year_col, baseline_year):
    results = []
    years = sorted(df[year_col].unique())
    years_comp = [y for y in years if y != baseline_year]

    for y in years_comp:
        subset = df[df[year_col].isin([baseline_year, y])]
        contingency = pd.crosstab(subset[feature], subset[year_col])
        chi2, p, dof, _ = chi2_contingency(contingency)

        results.append({
            "feature": feature,
            "year_ref": baseline_year,
            "year_comp": y,
            "chi2": chi2,
            "dof": dof,
            "p_value": p,
            "n_total": contingency.values.sum(),
        })

    return pd.DataFrame(results)


def compute_chi2_for_all_features(df, features, year_col, baseline_year):
    global_results = []
    pairwise_results = []

    for feature in features:
        global_results.append(
            chi2_feature_vs_year_global(df, feature, year_col)
        )
        pairwise_results.append(
            chi2_feature_vs_year_pairwise(df, feature, year_col, baseline_year)
        )

    global_df = pd.DataFrame(global_results)
    pairwise_df = pd.concat(pairwise_results, ignore_index=True)

    global_df["significant_5pct"] = global_df["p_value"] < 0.05
    global_df["significant_1pct"] = global_df["p_value"] < 0.01
    pairwise_df["significant_5pct"] = pairwise_df["p_value"] < 0.05
    pairwise_df["significant_1pct"] = pairwise_df["p_value"] < 0.01

    return global_df, pairwise_df

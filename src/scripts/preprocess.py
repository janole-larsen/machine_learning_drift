import pandas as pd

def define_target(df):
    df_bin = df.copy()
    df_bin["is_target"] = df_bin["class"].map({
        "unacc": 0,
        "acc": 0,
        "good": 1,
        "vgood": 1
    })
    df_bin.drop(columns=["class"], inplace=True)
    return df_bin
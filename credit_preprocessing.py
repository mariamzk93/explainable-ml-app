
import pandas as pd
import numpy as np

def clean_credit_data(X):

    # Create a copy to protect original data
    X = X.copy()

    # Replace abnormal employment values
    if "DAYS_EMPLOYED" in X.columns:

        X["DAYS_EMPLOYED"] = (
            X["DAYS_EMPLOYED"]
            .replace(365243, np.nan)
        )

    # Return cleaned dataset
    return X

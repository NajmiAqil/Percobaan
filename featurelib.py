import numpy as np
import pandas as pd

AGE_BINS = [-np.inf, 30, 45, 60, np.inf]
AGE_LABELS = ["Young Adult (<=30)", "Adult (31-45)", "Middle Age (46-60)", "Elderly (>60)"]

MODEL_COLS = [
    "annual_premium", "total_claims_paid", "risk_score",
    "visits_last_year", "days_hospitalized_last_3yrs", "medication_count",
    "had_major_procedure", "total_procedure",
    "smoker", "age_group", "has_chronic",
    "systolic_bp", "diastolic_bp", "hba1c",
]


def age_to_group(age):
    return str(pd.cut([age], bins=AGE_BINS, labels=AGE_LABELS)[0])

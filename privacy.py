
import pandas as pd
import hashlib

def mask_transaction_id(transaction_id):
    """Create a pseudonymous transaction reference."""
    return hashlib.sha256(
        str(transaction_id).encode()
    ).hexdigest()[:12]

def anonymize_transactions(df):
    """Remove direct identifiers and mask transaction references."""
    safe_df = df.copy()

    if "Cardholder_Name" in safe_df.columns:
        safe_df = safe_df.drop(columns=["Cardholder_Name"])

    if "Card_Number" in safe_df.columns:
        safe_df = safe_df.drop(columns=["Card_Number"])

    if "Transaction_ID" in safe_df.columns:
        safe_df["Transaction_ID"] = safe_df[
            "Transaction_ID"
        ].apply(mask_transaction_id)

    return safe_df

if __name__ == "__main__":
    sample = pd.DataFrame({
        "Transaction_ID": ["TX1001", "TX1002"],
        "Cardholder_Name": ["Alice Example", "Bob Example"],
        "Amount": [45.00, 920.00]
    })

    print("Original data:")
    print(sample)

    print("\nPrivacy-protected data:")
    print(anonymize_transactions(sample))


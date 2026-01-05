import polars as pl
import numpy as np

# Load the data
df = pl.read_csv("datasets/PDF_All_features.csv")

print("=" * 80)
print("DATASET DIAGNOSTIC REPORT")
print("=" * 80)

# Basic stats
print(f"\n1. DATASET SIZE")
print(f"   Total rows: {len(df)}")
print(f"   Benign (0): {(df['label'] == 0).sum()}")
print(f"   Malicious (1): {(df['label'] == 1).sum()}")

# Check for duplicate rows
print(f"\n2. DUPLICATE CHECK")
total_rows = len(df)
unique_rows = df.select(pl.all().exclude("file_path")).unique().height
print(f"   Total rows: {total_rows}")
print(f"   Unique rows (excluding file_path): {unique_rows}")
print(f"   Duplicates: {total_rows - unique_rows}")

# Check for all-zero rows (corrupted/unparsed PDFs)
print(f"\n3. CORRUPTED/EMPTY PDF CHECK")
print("   Looking for rows where most features are 0...")

# Check samples where critical features are all 0
corrupted_mask = (
    (pl.col("metadata_size") == 0) &
    (pl.col("page_count") == 0) &
    (pl.col("valid_pdf_header") == 0) &
    (pl.col("object_count") == 0) &
    (pl.col("entropy_of_streams") == 0.0)
)

corrupted = df.filter(corrupted_mask)
print(f"   Rows with all critical features = 0: {len(corrupted)}")
print(f"   - Benign: {(corrupted['label'] == 0).sum()}")
print(f"   - Malicious: {(corrupted['label'] == 1).sum()}")
print(f"   - This represents {len(corrupted) / len(df) * 100:.1f}% of the dataset")

# Check valid_pdf_header distribution
print(f"\n4. VALID_PDF_HEADER DISTRIBUTION")
header_by_label = df.group_by(["label", "valid_pdf_header"]).len().sort(["label", "valid_pdf_header"])
print(header_by_label)

# Calculate predictive power of valid_pdf_header alone
malicious_no_header = df.filter((pl.col("label") == 1) & (pl.col("valid_pdf_header") == 0)).height
total_malicious = (df["label"] == 1).sum()
benign_with_header = df.filter((pl.col("label") == 0) & (pl.col("valid_pdf_header") == 1)).height
total_benign = (df["label"] == 0).sum()

print(f"\n5. SINGLE FEATURE PREDICTIVE POWER")
print(f"   Malicious PDFs without valid header: {malicious_no_header}/{total_malicious} ({malicious_no_header/total_malicious*100:.1f}%)")
print(f"   Benign PDFs with valid header: {benign_with_header}/{total_benign} ({benign_with_header/total_benign*100:.1f}%)")

# Simple rule-based accuracy
correct_predictions = (
    df.filter((pl.col("valid_pdf_header") == 0) & (pl.col("label") == 1)).height +
    df.filter((pl.col("valid_pdf_header") == 1) & (pl.col("label") == 0)).height
)
simple_rule_accuracy = correct_predictions / len(df) * 100
print(f"\n   Accuracy of simple rule 'if valid_pdf_header==0 then malicious': {simple_rule_accuracy:.2f}%")

# Check entropy distribution
print(f"\n6. ENTROPY OF STREAMS BY LABEL")
benign_zero_entropy = df.filter((pl.col("label") == 0) & (pl.col("entropy_of_streams") == 0.0)).height
malicious_zero_entropy = df.filter((pl.col("label") == 1) & (pl.col("entropy_of_streams") == 0.0)).height
print(f"   Benign with entropy=0: {benign_zero_entropy}/{total_benign} ({benign_zero_entropy/total_benign*100:.1f}%)")
print(f"   Malicious with entropy=0: {malicious_zero_entropy}/{total_malicious} ({malicious_zero_entropy/total_malicious*100:.1f}%)")

# Show examples of corrupted malicious PDFs
print(f"\n7. SAMPLE OF CORRUPTED MALICIOUS PDFs")
corrupted_mal = df.filter(corrupted_mask & (pl.col("label") == 1)).head(3)
print(corrupted_mal.select(["file_path", "file_size", "page_count", "metadata_size", "valid_pdf_header", "entropy_of_streams", "label"]))

print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)
if simple_rule_accuracy > 80:
    print("⚠️  CRITICAL ISSUE DETECTED!")
    print(f"   A single feature (valid_pdf_header) achieves {simple_rule_accuracy:.1f}% accuracy.")
    print("   This indicates that a significant portion of malicious PDFs are fundamentally corrupted/unparsed files,")
    print("   not realistic phishing documents. The model is learning to detect file corruption,")
    print("   not actual malicious PDF characteristics.")
    print("\n   This will NOT generalize to real-world phishing attacks where malicious PDFs")
    print("   must appear legitimate to trick users.")
    print("\n   Recommendation: Consider filtering out these trivially distinguishable corrupted files")
    print("   from the training data or re-evaluate the data collection process to ensure")
    print("   malicious samples are representative of sophisticated attacks.")
else:
    print("No obvious single-feature leakage detected.")

print("=" * 80)

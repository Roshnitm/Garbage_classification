import splitfolders

INPUT_FOLDER = "dataset/standardized_256"
OUTPUT_FOLDER = "data/processed"

splitfolders.ratio(
    INPUT_FOLDER,
    output=OUTPUT_FOLDER,
    seed=42,
    ratio=(0.8, 0.2)  # train, test
)

print("✅ Dataset successfully split into train/test.")

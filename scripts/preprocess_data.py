import wfdb
import numpy as np
from collections import Counter

def preprocess_data(record_ids=None, window_size=180, data_dir="data"):
    """
    Preprocess ECG data into windowed segments and labels.
    """
    print("\nStep 2: Preprocessing data...")

    if record_ids is None:
        record_ids = ['100', '101', '102', '103', '104',
                      '105', '106', '107', '108', '109']

    half_window = window_size // 2
    segments, labels = [], []

    label_map = {
        'N': 0,  # Normal
        'L': 0,  # Left bundle branch block
        'R': 0,  # Right bundle branch block
        'A': 1,  # Atrial premature beat
        'V': 2,  # Premature ventricular contraction
        '/': -1,  # Ignore
        'f': -1   # Ignore
    }

    for record_id in record_ids:
        try:
            record = wfdb.rdrecord(f"{data_dir}/{record_id}")
            annotation = wfdb.rdann(f"{data_dir}/{record_id}", "atr")
            signal = record.p_signal[:, 0] # type: ignore
            signal = (signal - np.mean(signal)) / np.std(signal)

            ann_samples = annotation.sample
            ann_symbols = annotation.symbol

            for idx, sample in enumerate(ann_samples):
                label = ann_symbols[idx] # type: ignore
                if label in label_map and label_map[label] != -1:
                    if sample > half_window and sample + half_window < len(signal):
                        segment = signal[sample - half_window: sample + half_window]
                        segments.append(segment)
                        labels.append(label_map[label])

            print(f"Record {record_id}: extracted {len(labels)} valid segments so far.")

        except Exception as e:
            print(f"Error processing record {record_id}: {e}")

    if not segments:
        raise ValueError("No valid ECG segments were extracted. Check data/records.")

    X = np.array(segments).reshape(len(segments), window_size, 1)
    y = np.array(labels)

    print("\nAll records processed successfully.")
    print("Total ECG segments:", X.shape[0])
    print("Each segment shape:", X.shape[1:])
    print("Class distribution:", Counter(y))

    return X, y


if __name__ == "__main__":
    X, y = preprocess_data()

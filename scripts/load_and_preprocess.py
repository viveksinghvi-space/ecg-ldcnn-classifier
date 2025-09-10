import wfdb
import matplotlib.pyplot as plt

def explore_record(record_id="100", data_dir="data"):
    """
    Load and visualize one record for exploration.
    """
    print(f"\nExploring record {record_id}...")

    record = wfdb.rdrecord(f"{data_dir}/{record_id}")
    annotation = wfdb.rdann(f"{data_dir}/{record_id}", "atr")

    signal = record.p_signal[:, 0] # type: ignore
    ann_samples = annotation.sample
    ann_symbols = annotation.symbol

    # Plot first 1000 samples
    plt.figure(figsize=(15, 4))
    plt.plot(signal[:1000], label="ECG Signal (Lead 0)")
    plt.scatter(ann_samples[:10], signal[ann_samples[:10]],
                color="red", label="Annotations")
    plt.title(f"ECG Signal from Record {record_id}")
    plt.xlabel("Sample Index")
    plt.ylabel("Amplitude (mV)")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Print annotation info
    print("First 10 annotation symbols:", ann_symbols[:10]) # type: ignore
    print("Corresponding sample positions:", ann_samples[:10])


if __name__ == "__main__":
    explore_record("100")

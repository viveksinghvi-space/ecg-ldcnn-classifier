import wfdb

def download_records(records_to_download=None, dl_dir="data"):
    """
    Download specific records from MIT-BIH Arrhythmia Database.
    """
    if records_to_download is None:
        records_to_download = ['100', '101', '102', '103', '104',
                               '105', '106', '107', '108', '109']

    print(f"\nStep 1: Downloading records {records_to_download} to '{dl_dir}'...")
    wfdb.dl_database(
        'mitdb',
        dl_dir=dl_dir,
        records=records_to_download  # type: ignore
    )
    print("Download complete.")


if __name__ == "__main__":
    download_records()

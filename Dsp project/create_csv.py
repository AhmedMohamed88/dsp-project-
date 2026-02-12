import numpy as np
import pandas as pd
import os


def append_txt_to_csv(file_paths, csv_path):
    if os.path.isfile(csv_path):
        existing_df = pd.read_csv(csv_path)
    else:
        existing_df = pd.DataFrame()

    for idx, file_path in enumerate(file_paths):
        with open(file_path, 'r') as file:
            data = file.read()

        rows = np.array([line.split('|')[:-1] for line in data.strip().split('\n')])
        df = pd.DataFrame(rows)

        df['State'] = idx
        if not existing_df.empty and idx in existing_df['State'].values:
            print(f"Data from {file_path} with label {idx} already exists in {csv_path}.")
            continue

        if not os.path.isfile(csv_path):
            df.to_csv(csv_path, index=False, header=True)
        else:
            df.to_csv(csv_path, mode='a', index=False, header=False)

        print(f"Data from {file_path} has been appended to {csv_path} with state {idx}")


file_path_train = ['Normal&RBBB/Normal_Train.txt', 'Normal&RBBB/RBBB_Train.txt']
csv_path = "Train.csv"
append_txt_to_csv(file_path_train, csv_path)


file_path_test = ['Normal&RBBB/Normal_Test.txt', 'Normal&RBBB/RBBB_Test.txt']
csv_path = "Test.csv"
append_txt_to_csv(file_path_test, csv_path)

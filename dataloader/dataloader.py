"""
Dataset loaders for the XJTU and TJU battery datasets used in the paper.

Each battery's charging-cycle CSV is read, cleaned (outlier removal via the
3-sigma rule), normalized, and split into consecutive-step pairs
(x1, y1) -> (x2, y2) used to compute the Monotonicity Constraint Loss.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from utils.util import write_to_txt


class BatteryDataset:
    """Shared preprocessing and dataloader-construction logic."""

    def __init__(self, args):
        self.normalization = True
        self.normalization_method = args.normalization_method  # 'min-max' or 'z-score'
        self.args = args

    @staticmethod
    def _3_sigma_outlier_index(series):
        """Return the indices of values outside mean +/- 3*std."""
        rule = (series.mean() - 3 * series.std() > series) | (series.mean() + 3 * series.std() < series)
        return np.arange(series.shape[0])[rule]

    def _remove_outliers(self, df):
        """Drop infinite/NaN values and any row flagged by the 3-sigma rule."""
        df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

        out_index = set()
        for col in df.columns:
            out_index.update(self._3_sigma_outlier_index(df[col]))

        df = df.drop(list(out_index), axis=0).reset_index(drop=True)
        return df

    def read_one_csv(self, file_name, nominal_capacity=None):
        """Read a single battery's CSV, clean it, and normalize the features."""
        df = pd.read_csv(file_name)
        df.insert(df.shape[1] - 1, 'cycle index', np.arange(df.shape[0]))
        df = self._remove_outliers(df)

        if nominal_capacity is not None:
            df['capacity'] = df['capacity'] / nominal_capacity
            features = df.iloc[:, :-1]

            if self.normalization_method == 'min-max':
                features = 2 * (features - features.min()) / (features.max() - features.min()) - 1
            elif self.normalization_method == 'z-score':
                features = (features - features.mean()) / features.std()

            df.iloc[:, :-1] = features

        return df

    def load_one_battery(self, path, nominal_capacity=None):
        """Split a single battery's data into consecutive-step pairs (t, t+1)."""
        df = self.read_one_csv(path, nominal_capacity)
        x = df.drop(columns=["capacity"]).values
        y = df["capacity"].values

        x1, x2 = x[:-1], x[1:]
        y1, y2 = y[:-1], y[1:]
        return (x1, y1), (x2, y2)

    def load_all_battery(self, path_list, nominal_capacity):
        """
        Read multiple battery CSVs and package them into train/valid/test
        dataloaders. Returns a dict with the following splits:

          'train' / 'valid' / 'test' : an 80/20 train-valid split of the
              first 80% of path_list, with the remaining 20% held out as test
              (used when path_list mixes train and test battery IDs already
              split upstream).
          'train_2' / 'valid_2' : an 80/20 random split of the full
              path_list (used when path_list contains only training IDs).
          'test_3' : the full path_list wrapped as a single non-shuffled
              dataloader (used when path_list contains only test IDs).
        """
        X1, X2, Y1, Y2 = [], [], [], []

        if self.args.log_dir is not None and self.args.save_folder is not None:
            save_name = os.path.join(self.args.save_folder, self.args.log_dir)
            write_to_txt(save_name, 'data path:')
            write_to_txt(save_name, str(path_list))

        for path in path_list:
            (x1, y1), (x2, y2) = self.load_one_battery(path, nominal_capacity)
            X1.append(x1)
            X2.append(x2)
            Y1.append(y1)
            Y2.append(y2)

        X1 = np.concatenate(X1, axis=0)
        X2 = np.concatenate(X2, axis=0)
        Y1 = np.concatenate(Y1, axis=0)
        Y2 = np.concatenate(Y2, axis=0)

        tensor_X1 = torch.from_numpy(X1).float()
        tensor_X2 = torch.from_numpy(X2).float()
        tensor_Y1 = torch.from_numpy(Y1).float().view(-1, 1)
        tensor_Y2 = torch.from_numpy(Y2).float().view(-1, 1)

        # Optional: inject Gaussian noise into the SOH observations (for robustness studies).
        if hasattr(self.args, 'noise_std') and self.args.noise_std > 0:
            noise_std = self.args.noise_std
            tensor_Y1 = tensor_Y1 + noise_std * torch.randn_like(tensor_Y1)
            tensor_Y2 = tensor_Y2 + noise_std * torch.randn_like(tensor_Y2)

        # Split 1: first 80% for train/valid, last 20% held out as test.
        split = int(tensor_X1.shape[0] * 0.8)
        train_X1, test_X1 = tensor_X1[:split], tensor_X1[split:]
        train_X2, test_X2 = tensor_X2[:split], tensor_X2[split:]
        train_Y1, test_Y1 = tensor_Y1[:split], tensor_Y1[split:]
        train_Y2, test_Y2 = tensor_Y2[:split], tensor_Y2[split:]

        train_X1, valid_X1, train_X2, valid_X2, train_Y1, valid_Y1, train_Y2, valid_Y2 = \
            train_test_split(train_X1, train_X2, train_Y1, train_Y2, test_size=0.2, random_state=420)

        train_loader = DataLoader(TensorDataset(train_X1, train_X2, train_Y1, train_Y2),
                                   batch_size=self.args.batch_size, shuffle=True)
        valid_loader = DataLoader(TensorDataset(valid_X1, valid_X2, valid_Y1, valid_Y2),
                                   batch_size=self.args.batch_size, shuffle=True)
        test_loader = DataLoader(TensorDataset(test_X1, test_X2, test_Y1, test_Y2),
                                  batch_size=self.args.batch_size, shuffle=False)

        # Split 2: random 80/20 split of the full path_list.
        train_X1_2, valid_X1_2, train_X2_2, valid_X2_2, train_Y1_2, valid_Y1_2, train_Y2_2, valid_Y2_2 = \
            train_test_split(tensor_X1, tensor_X2, tensor_Y1, tensor_Y2, test_size=0.2, random_state=420)

        train_loader_2 = DataLoader(TensorDataset(train_X1_2, train_X2_2, train_Y1_2, train_Y2_2),
                                     batch_size=self.args.batch_size, shuffle=True)
        valid_loader_2 = DataLoader(TensorDataset(valid_X1_2, valid_X2_2, valid_Y1_2, valid_Y2_2),
                                     batch_size=self.args.batch_size, shuffle=True)

        # Split 3: the full path_list as a single non-shuffled loader.
        test_loader_3 = DataLoader(TensorDataset(tensor_X1, tensor_X2, tensor_Y1, tensor_Y2),
                                    batch_size=self.args.batch_size, shuffle=False)

        return {
            'train': train_loader, 'valid': valid_loader, 'test': test_loader,
            'train_2': train_loader_2, 'valid_2': valid_loader_2,
            'test_3': test_loader_3
        }


class XJTUdata(BatteryDataset):
    """XJTU dataset: 55 batteries, 2.0 Ah nominal capacity, six aging protocols."""

    def __init__(self, root, args):
        super(XJTUdata, self).__init__(args)
        self.root = root
        self.file_list = os.listdir(root)
        self.num = len(self.file_list)
        self.batch_names = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']
        self.nominal_capacity = 2.0 if self.normalization else None

    def read_one_batch(self, batch='2C'):
        """Read all CSVs belonging to one aging protocol (e.g. '2C')."""
        if isinstance(batch, int):
            batch = self.batch_names[batch]
        assert batch in self.batch_names, 'batch must be one of {}'.format(self.batch_names)

        file_list = [os.path.join(self.root, f) for f in self.file_list if batch in f]
        return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)

    def read_all(self, specific_path_list=None):
        """Read all CSVs, or only those in specific_path_list if provided."""
        if specific_path_list is None:
            file_list = [os.path.join(self.root, f) for f in self.file_list]
            return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        return self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)


class TJUdata(BatteryDataset):
    """TJU dataset: 130 cells across three chemistries (NCA, NCM, NCM+NCA)."""

    def __init__(self, root, args):
        super(TJUdata, self).__init__(args)
        self.root = root
        self.batches = ['Dataset_1_NCA_battery', 'Dataset_2_NCM_battery', 'Dataset_3_NCM_NCA_battery']
        self.nominal_capacities = [3.5, 3.5, 2.5] if self.normalization else [None, None, None]

    def read_one_batch(self, batch):
        """Read all CSVs belonging to one chemistry batch (0, 1, or 2)."""
        assert batch in [0, 1, 2], 'batch must be one of [0, 1, 2]'
        batch_root = os.path.join(self.root, self.batches[batch])
        path_list = [os.path.join(batch_root, f) for f in os.listdir(batch_root)]
        return self.load_all_battery(path_list=path_list, nominal_capacity=self.nominal_capacities[batch])

    def read_all(self, specific_path_list):
        """Read the CSVs in specific_path_list, inferring the batch from the first path."""
        nominal_capacity = None
        for i, batch in enumerate(self.batches):
            if batch in specific_path_list[0]:
                nominal_capacity = self.nominal_capacities[i]
                break
        return self.load_all_battery(path_list=specific_path_list, nominal_capacity=nominal_capacity)

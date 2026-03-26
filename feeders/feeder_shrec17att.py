import json
import random

import numpy as np
from torch.utils.data import Dataset


class Feeder(Dataset):
    def __init__(
        self,
        data_path,
        label_path,
        repeat=1,
        label_flag=28,
        random_choose=True,
        random_shift=False,
        random_move=False,
        window_size=180,
        normalization=False,
        debug=False,
        use_mmap=True,
        palm_idx: int = 1,
        attention_pad: bool = True,
        attention_temperature: float = 1.0,
    ):
        self.nw_hand17_root = "data/shrec/shrec17_jsons/"

        if "val" in label_path:
            self.train_val = "val"
            with open(self.nw_hand17_root + "test_samples.json", "r") as f1:
                json_file = json.load(f1)
            self.data_dict = json_file
            self.flag = "test_jsons/"
        else:
            self.train_val = "train"
            with open(self.nw_hand17_root + "train_samples.json", "r") as f2:
                json_file = json.load(f2)
            self.data_dict = json_file
            self.flag = "train_jsons/"

        self.bone = [
            (1, 2),
            (3, 1),
            (4, 3),
            (5, 4),
            (6, 5),
            (7, 2),
            (8, 7),
            (9, 8),
            (10, 9),
            (11, 2),
            (12, 11),
            (13, 12),
            (14, 13),
            (15, 2),
            (16, 15),
            (17, 16),
            (18, 17),
            (19, 2),
            (20, 19),
            (21, 20),
            (22, 21),
            (2, 2),
        ]

        # palm joint index (0-based). Default 1 -> second joint. Can be overridden via feeder args in config.
        self.palm_idx = palm_idx

        self.load_data()
        self.data_path = data_path
        self.repeat = repeat
        self.window_size = window_size
        self.label_flag = label_flag
        self.attention_pad = attention_pad
        self.attention_temperature = attention_temperature

        self.label = []
        for index in range(len(self.data_dict)):
            info = self.data_dict[index]
            if self.label_flag == 14:
                self.label.append(int(info["label_14"]) - 1)
            elif self.label_flag == 28:
                self.label.append(int(info["label_28"]) - 1)

        self.debug = debug
        self.label_path = label_path
        self.random_choose = random_choose
        self.random_shift = random_shift
        self.random_move = random_move
        self.normalization = normalization
        self.use_mmap = use_mmap

    def load_data(self):
        self.data = []  # data: T N C
        for data in self.data_dict:
            file_name = data["file_name"]
            with open(self.nw_hand17_root + self.flag + file_name + ".json", "r") as f:
                json_file = json.load(f)
            skeletons = json_file["skeletons"]
            value = np.array(skeletons)
            self.data.append(value)

    def random_translation(self, ske_data):
        translate = np.eye(3)
        random.random()
        t_x = random.uniform(-0.01, 0.01)
        t_y = random.uniform(-0.01, 0.01)
        t_z = random.uniform(-0.01, 0.01)

        translate[0, 0] = translate[0, 0] + t_x
        translate[1, 1] = translate[1, 1] + t_y
        translate[2, 2] = translate[2, 2] + t_z

        data = np.dot(ske_data, translate)
        return data

    def _frame_scores(self, data_joint):
        frame_energy = np.linalg.norm(data_joint, axis=2)
        return frame_energy.mean(axis=1)

    def _softmax(self, scores):
        shifted = scores - scores.max()
        exp_scores = np.exp(shifted)
        return exp_scores / (exp_scores.sum() + 1e-12)

    def _attention_resample(self, data_joint):
        """
        Resample along temporal dim with attention-style importance.

        - T == window_size: keep unchanged.
        - T > window_size: keep top important frames (chronological order).
        - T < window_size: keep each original frame once, then duplicate high-
          importance frames more times to fill window_size (e.g., ABCD -> ABBBCDD).
        """
        T, _, _ = data_joint.shape
        if T == self.window_size:
            return data_joint

        scores = self._frame_scores(data_joint)
        weights = self._softmax(scores / max(self.attention_temperature, 1e-6))

        if T > self.window_size:
            top_idx = np.argsort(scores)[-self.window_size :]
            top_idx = np.sort(top_idx)
            return data_joint[top_idx]

        # T < window_size: duplicate important frames to fill target length.
        # Start from one copy for each original frame to preserve sequence.
        extra = self.window_size - T
        if extra <= 0:
            return data_joint

        ideal_extra = weights * extra
        add_counts = np.floor(ideal_extra).astype(int)
        remain = extra - int(add_counts.sum())

        if remain > 0:
            # Largest remainder method: allocate leftover copies to most important
            # (or highest fractional remainder) frames.
            frac = ideal_extra - add_counts
            order = np.lexsort((-weights, -frac))
            for i in range(remain):
                add_counts[order[-1 - (i % T)]] += 1

        # Build repeated temporal indices in original order.
        # total count per frame = 1 (original) + attention-based duplicates.
        counts = 1 + add_counts
        indices = np.repeat(np.arange(T), counts)
        return data_joint[indices]

    def __len__(self):
        return len(self.data_dict) * self.repeat

    def __iter__(self):
        return self

    def __getitem__(self, index):
        label = self.label[index % len(self.data_dict)]
        value = self.data[index % len(self.data_dict)]

        # base random translation augmentation
        data_joint = self.random_translation(value)  # T, N, C
        T, N, C = data_joint.shape

        # attention-based resample or zero-pad to window_size
        if self.attention_pad:
            data_joint = self._attention_resample(data_joint)
        else:
            temp_joint = np.zeros([self.window_size, N, C])
            temp_joint[:T, :, :] = data_joint
            data_joint = temp_joint  # T, N, C

        # palm-based normalization: subtract palm joint coordinates per frame
        if 0 <= self.palm_idx < N:
            palm_coords = data_joint[:, self.palm_idx, :].copy()  # (T, C)
            data_joint = data_joint - palm_coords[:, None, :]

        # support multi-modal data_path like 'joint+bone+motion'
        modalities = self.data_path.split("+") if isinstance(self.data_path, str) else [self.data_path]
        mod_list = []

        # joint modality
        if "joint" in modalities:
            mod_list.append(data_joint)

        # bone modality
        if "bone" in modalities:
            data_bone = np.zeros_like(data_joint)
            # bone pairs in self.bone use 1-based indices; convert to 0-based
            for bone_idx in range(len(self.bone)):
                a, b = self.bone[bone_idx]
                a_idx = a - 1
                b_idx = b - 1
                if 0 <= a_idx < N and 0 <= b_idx < N:
                    data_bone[:, a_idx, :] = data_joint[:, a_idx, :] - data_joint[:, b_idx, :]
            mod_list.append(data_bone)

        # motion modality (frame-wise differences)
        if "motion" in modalities:
            data_motion = np.zeros_like(data_joint)
            data_motion[:-1, :, :] = data_joint[1:, :, :] - data_joint[:-1, :, :]
            mod_list.append(data_motion)

        # concatenate modalities along channel dim
        if len(mod_list) > 1:
            # each mod: (T, N, C) -> concat on C
            data_cat = np.concatenate(mod_list, axis=2)  # T, N, C_total
        else:
            data_cat = mod_list[0]

        # transpose to (C, T, N) and reshape to (C, T, N, 1)
        data = np.transpose(data_cat, (2, 0, 1))
        C_total, T, N = data.shape
        data = np.reshape(data, (C_total, T, N, 1))  # C, T, N, 1

        return data, label, index

    def top_k(self, score, top_k):
        rank = score.argsort()

        hit_top_k = [l in rank[i, -top_k:] for i, l in enumerate(self.label)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)


class feeder(Feeder):
    """Backward-compatible alias for configs that reference feeder.feeder."""


def import_class(name):
    components = name.split(".")
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod

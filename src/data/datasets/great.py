from pathlib import Path

import numpy as np

from src.data.datasets.base import Dataset, Session, concat_trials
from src.data.datasets.ninapro import glove_to_canonical
from src.data.download import RemoteFile
from src.data.joints import CYBERGLOVE_18

# Dryad (doi:10.5061/dryad.8sf7m0czv) only serves one 3.8 GB zip and refuses scripted downloads. The same files are
# in the authors' GitHub repository, one folder per participant, day and block; the commit is pinned.
REPO = "https://raw.githubusercontent.com/MoveR-Digital-Health-and-Care-Hub/posture_dataset_collection"
COMMIT = "d1a7bdcc15075516262216c3c1c223ccbe5bea1a"
FILES = ["emg_data.hdf5", "glove_data.hdf5", "trials.csv"]  # finger_data.hdf5 (5 finger positions) not used
# trials.csv grasp id of rest, stored as stimulus 0; the other grasp ids are the cues of config/great.yaml. From
# graspsDict of the repository's posture_data_collection.py (its icon ids, 1 lateral ... 5 rest, 6 tripod, only number
# the pictures); the data agree: 6 has the lowest EMG (~14 uV, alike in every participant), 5 the most extended glove
REST = 6


class GREAT(Dataset):
    name = "great"

    def subjects(self) -> list[str]:
        return [f"p{i}" for i in range(1, 9)]

    def sessions(self, subject: str) -> list[str]:
        return [f"day{d}_block{b}" for d in (1, 2) for b in (1, 2)]

    def files_to_download(self, subject: str) -> list[RemoteFile]:
        i = subject[1:]
        return [
            RemoteFile(
                url=f"{REPO}/{COMMIT}/data/participant_{i}/participant{i}_{session}/{file}",
                name=f"{subject}_{session}_{file}",
            )
            for session in self.sessions(subject)
            for file in FILES
        ]

    def load_session(self, subject: str, session: str, raw_dir: Path) -> Session:
        """The 150 trials of a block (5 s each, 3 s apart, not recorded in between) joined in order."""
        import h5py
        import pandas as pd

        prefix = raw_dir / f"{subject}_{session}_"
        trials_table = pd.read_csv(f"{prefix}trials.csv", index_col=0)
        trials = []
        with h5py.File(f"{prefix}emg_data.hdf5") as emg_file, h5py.File(f"{prefix}glove_data.hdf5") as glove_file:
            for row in trials_table.itertuples():
                key = str(row.row_number)
                emg = np.asarray(emg_file[key], np.float32).T
                kin = glove_to_canonical(np.asarray(glove_file[key], np.float32).T, CYBERGLOVE_18)
                stimulus = 0 if row.grasp == REST else row.grasp
                trials.append((emg, kin, np.full(len(kin), stimulus, np.int16)))

        emg, kin, stimulus, starts = concat_trials(trials, 1)
        info = {
            "condition": "intact",
            "label_source": "measured",
            "kin_units": "rad_uncalibrated",
            "task": "5 grasps + rest held at 5 arm positions, trials joined",
            "trial_arm_positions": trials_table["target_position"].astype(int).tolist(),
        }
        return Session(
            subject,
            session,
            emg=np.ascontiguousarray(emg),
            fs=self.config.native_fs,
            kin=kin,
            kin_fs=self.config.native_fs,
            stimulus=stimulus,
            info=info,
            segments=starts,
        )

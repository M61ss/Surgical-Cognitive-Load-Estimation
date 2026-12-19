"""IREye4Task dataset for cognitive load classification.

Each task (see `find_tasks`) is cut into windows of `num_frames` frames (see `split_windows`).
A sample is one window or, with mil=True, all the windows of a task (a MIL bag).
Each item is (x, label), with label 0 = low load and 1 = high load, and x:

    modality   mil=False       mil=True
    'pupil'    (T, F)          (K, T, F)          per frame: the F `pupil_features` among
                                                  pupil x center, y center and diameter
    'video'    (C, T, H, W)    (K, C, T, H, W)    frames after `transform`

T = num_frames, K = windows of the task. The subject and block of item i are in dataset.samples[i].

Row i of tasks_subN.csv and of eye?_subN.txt is frame i of the video (frame_{i:06d}.jpg).
"""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


DATASET_DIR = Path('/work/cvcs2026/LZMM/IREye4Task')
FRAME_RATE = 60  # fps of the eye videos
PUPIL_FEATURES = ('x', 'y', 'diameter')  # columns of read_pupil

# Actions of each block that are part of the task (see IREYE4TASK_dataset_instruction.pdf).
# All the other rows (pause, preTask, rating, befExp, ...) are left out.
TASK_ACTIONS = {
    'cogL': {'Task'}, 'cogH': {'Task'},
    'perL': {'Task'}, 'perH': {'Task'},
    'phyL': {'Task'}, 'phyH': {'Task'},
    'comL': {'lisnH', 'spkL'}, 'comH': {'spkH', 'lisnL'},
}
LOAD_MAP = {
    'cogL': 0, 'perL': 0, 'phyL': 0, 'comL': 0,
    'cogH': 1, 'perH': 1, 'phyH': 1, 'comH': 1,
}

# Default subject split. Subjects 15 and 20 have no video (only landmarks).
TRAIN_SUBJECTS = list(range(1, 13))
VAL_SUBJECTS = [13, 14, 16]
TEST_SUBJECTS = [17, 18, 19]
ALL_SUBJECTS = list(range(1, 21))
VIDEO_SUBJECTS = [s for s in ALL_SUBJECTS if s not in (15, 20)]


def resize_with_padding(image, target_size=(224, 224)):
    target_h, target_w = target_size
    height, width = image.shape[:2]
    scale = min(target_w / width, target_h / height)
    resized_w = round(width * scale)
    resized_h = round(height * scale)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    image = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)

    top = (target_h - resized_h) // 2
    bottom = target_h - resized_h - top
    left = (target_w - resized_w) // 2
    right = target_w - resized_w - left
    return cv2.copyMakeBorder(
        image,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=int(image.mean()),
    )


@lru_cache
def eye_name(subject, dataset_dir=DATASET_DIR):
    """'eye0_subN', or 'eye1_subN' for the subjects recorded with the other camera (6, 10, 11)."""
    for eye in ('eye0', 'eye1'):
        if (Path(dataset_dir) / f'{eye}_sub{subject}.txt').is_file():
            return f'{eye}_sub{subject}'
    raise FileNotFoundError(f'No eye?_sub{subject}.txt in {dataset_dir}')


@lru_cache
def read_tasks(subject, dataset_dir=DATASET_DIR):
    """tasks_subN.csv as a DataFrame with columns block and action, one row per frame."""
    tasks = pd.read_csv(Path(dataset_dir) / f'tasks_sub{subject}.csv')
    tasks.columns = ['block', 'action']
    return tasks


@lru_cache
def read_pupil(subject, dataset_dir=DATASET_DIR):
    """(N, 3) pupil x center, y center and diameter of every frame of a subject.

    They come from the ellipse fitted on the pupil landmarks (21-28 in the paper); the diameter is
    the geometric mean of its axes. eye?_subN.txt has one header line, then per frame:
    timestamp, eye state, x of the 28 landmarks, y of the 28 landmarks.
    """
    path = Path(dataset_dir) / f'{eye_name(subject, dataset_dir)}.txt'
    data = pd.read_csv(path, sep=r'\s+', skiprows=1, header=None).to_numpy(np.float32)
    xs, ys = data[:, 2:30], data[:, 30:58]
    points = np.ascontiguousarray(np.stack([xs[:, 20:28], ys[:, 20:28]], axis=2))  # (N, 8, 2)
    pupil = np.zeros((len(points), 3), dtype=np.float32)
    for i, frame_points in enumerate(points):
        (xc, yc), (a, b), _ = cv2.fitEllipse(frame_points)
        pupil[i] = xc, yc, np.sqrt(a * b)
    return pupil


def find_tasks(tasks, group_by='trial'):
    """Rows of each task of a subject, as a list of (block, rows).

    group_by:
    - 'action': rows with the same block and action. For com, listening and speaking are two tasks.
    - 'trial': consecutive task rows of the same block, e.g. one addition of cog or one question
      of com (listening and speaking together).
    - 'block': all the trials of a block, e.g. the 5 additions before the rating; the rows between
      the trials are left out.
    """
    if group_by not in ('action', 'trial', 'block'):
        raise ValueError("group_by must be 'action', 'trial' or 'block'")
    blocks, actions = tasks['block'].to_numpy(), tasks['action'].to_numpy()
    rows = np.flatnonzero([a in TASK_ACTIONS.get(b, ()) for b, a in zip(blocks, actions)])
    if len(rows) == 0:
        return []

    key = blocks[rows] + '/' + actions[rows] if group_by == 'action' else blocks[rows]
    new_task = key[1:] != key[:-1]
    if group_by != 'block':
        new_task |= np.diff(rows) > 1  # a non-task row in between ends the task
    return [(blocks[r[0]], r) for r in np.split(rows, np.flatnonzero(new_task) + 1)]


def split_windows(rows, num_frames, frame_stride=1, clip_stride=None, min_frames=None):
    """(K, num_frames) rows of the windows of a task.

    A window takes num_frames rows, one every frame_stride. Windows start every clip_stride rows;
    the default, num_frames * frame_stride, gives consecutive windows without overlap.
    The rows after the last complete window (or the whole task, if it is shorter than a window)
    form one more window if they give at least min_frames frames: it is padded by repeating its
    last frame. With min_frames=None only complete windows are kept.
    """
    if clip_stride is None:
        clip_stride = num_frames * frame_stride
    span = (num_frames - 1) * frame_stride + 1
    starts = range(0, len(rows) - span + 1, clip_stride)
    windows = [rows[s:s + span:frame_stride] for s in starts]

    if min_frames is not None:
        last = rows[(starts[-1] + clip_stride if starts else 0)::frame_stride][:num_frames]
        if len(last) >= min_frames:
            windows.append(np.pad(last, (0, num_frames - len(last)), mode='edge'))
    return np.array(windows, dtype=np.int64).reshape(-1, num_frames)


class Sample(NamedTuple):
    subject: int
    block: str
    rows: np.ndarray  # frames of the sample: (T,), or (K, T) with mil=True


class IREye4Task(Dataset):
    """IREye4Task windows (mil=False) or tasks as bags of windows (mil=True).

    Args:
        subjects: subject ids, e.g. TRAIN_SUBJECTS, or all but one for leave-one-subject-out.
        modality: 'pupil' (features from the landmarks, in memory) or 'video' (JPG frames).
        pupil_features: only for 'pupil', the features of each frame, in this order: any of
            'x', 'y' and 'diameter', e.g. ('diameter',) or 'diameter' for the diameter only.
        mil: one sample per task, with all its windows, instead of one per window.
        group_by: 'action', 'trial' or 'block', what a task is (see find_tasks).
        num_frames, frame_stride, clip_stride, min_frames: windows of a task (see split_windows).
        transform: only for 'video', applied to each window as a (T, 1, H, W) float tensor in
            [0, 1], e.g. resize, augmentation, gray to RGB and normalization.
        dataset_dir: folder with tasks_subN.csv, eye?_subN.txt and the eye?_subN frame folders.
    """

    def __init__(self, subjects, modality='pupil', pupil_features=PUPIL_FEATURES, mil=False,
                 group_by='trial', num_frames=32, frame_stride=1, clip_stride=None, min_frames=None,
                 transform=None, dataset_dir=DATASET_DIR):
        if modality not in ('pupil', 'video'):
            raise ValueError("modality must be 'pupil' or 'video'")
        if isinstance(pupil_features, str):
            pupil_features = (pupil_features,)
        if not pupil_features or not set(pupil_features) <= set(PUPIL_FEATURES):
            raise ValueError(f'pupil_features must be some of {PUPIL_FEATURES}')
        self.modality = modality
        self.transform = transform
        self.dataset_dir = Path(dataset_dir)

        self.samples = []
        for subject in subjects:
            for block, rows in find_tasks(read_tasks(subject, dataset_dir), group_by):
                windows = split_windows(rows, num_frames, frame_stride, clip_stride, min_frames)
                if len(windows) == 0:
                    continue
                if mil:
                    self.samples.append(Sample(subject, block, windows))
                else:
                    self.samples += [Sample(subject, block, w) for w in windows]

        if modality == 'pupil':
            # Keep only the chosen columns: (N, F) per subject
            columns = [PUPIL_FEATURES.index(f) for f in pupil_features]
            self.pupil = {s: read_pupil(s, dataset_dir)[:, columns] for s in subjects}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        subject, block, rows = self.samples[i]
        if self.modality == 'pupil':
            x = torch.from_numpy(self.pupil[subject][rows])
        elif rows.ndim == 1:
            x = self.load_video(subject, rows)
        else:
            x = torch.stack([self.load_video(subject, window) for window in rows])
        return x, LOAD_MAP[block]

    def load_video(self, subject, frames):
        """(C, T, H, W) video of the given frames, after transform."""
        frame_dir = self.dataset_dir / eye_name(subject, self.dataset_dir)
        images = []
        for frame in frames:
            path = frame_dir / f'frame_{frame:06d}.jpg'
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f'Missing frame {path}: run utilities/video2frame.py')
            images.append(resize_with_padding(image))
        video = torch.from_numpy(np.stack(images)).unsqueeze(1).float() / 255  # (T, 1, H, W)
        if self.transform is not None:
            video = self.transform(video)
        return video.transpose(0, 1)


def loso(subjects=VIDEO_SUBJECTS, train_transform=None, eval_transform=None, **dataset_args):
    """Leave-one-subject-out folds, as (test_subject, train, val, test) datasets.

    Each subject is the test set once; the next subject in the list is the validation set and the
    others are the training set. dataset_args go to every IREye4Task (modality, mil, num_frames, ...);
    train_transform goes to the training set, eval_transform to the validation and test sets.

        for test_subject, train_ds, val_ds, test_ds in loso(modality='pupil', mil=True, num_frames=32):
            ...
    """
    for i, test_subject in enumerate(subjects):
        val_subject = subjects[(i + 1) % len(subjects)]
        train_subjects = [s for s in subjects if s not in (test_subject, val_subject)]
        yield (
            test_subject,
            IREye4Task(train_subjects, transform=train_transform, **dataset_args),
            IREye4Task([val_subject], transform=eval_transform, **dataset_args),
            IREye4Task([test_subject], transform=eval_transform, **dataset_args),
        )

"""Feature extraction for taxi-driver trajectories — autograder-compatible.

Produces the 6 legacy features per step that the course autograder ships
in its pre-built test pickle:
    [distance, speed, status, time_code, is_workday, area_block]
with PAD_VALUE = -1.0 for short-window padding.

Auto-detects whether the input has the 'plate' column (training schema, 6
cols) or not (validation/test schema, 5 cols).

Usage:
    python extract_feature.py
    python extract_feature.py --input data/validation_data.pkl --output val20_feature_all.pkl
"""
import os
import argparse
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from math import radians, cos, sin, asin, sqrt
from tqdm import tqdm

SEQUENCE_LENGTH = 100
PAD_VALUE = -1.0
N_FEATURES = 6


def get_time_code(dt):
    h = dt.hour
    if h < 8:
        return 0.0
    elif h < 16:
        return 0.5
    else:
        return 1.0


def area_block(lon, lat):
    if (lon < 113.8) or (lat < 22.45) or (lon > 114.3) or (lat > 22.85):
        return -1.0
    lon_val = int((lon - 113.8) / 0.1)
    lat_val = int((lat - 22.45) / 0.1)
    return (lon_val + lat_val * 6) / 30.0


def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * 6371.0 * asin(sqrt(max(0.0, min(1.0, a))))


def feature_engineer_one(arr, has_plate):
    cols = (['plate'] if has_plate else []) + [
        'longitude', 'latitude', 'second_since_midnight', 'status', 'time'
    ]
    df = pd.DataFrame(arr, columns=cols)
    if len(df) < 5:
        return None

    df['time'] = pd.to_datetime(df['time'], errors='coerce')
    df = df.dropna(subset=['time']).sort_values('time').reset_index(drop=True)
    if len(df) < 5:
        return None

    df['time_diff'] = df['time'].diff().dt.total_seconds().fillna(0.0)
    df['time_code'] = df['time'].apply(get_time_code)
    df['is_workday'] = df['time'].dt.dayofweek.apply(lambda d: 1.0 if d < 5 else 0.0)
    df['area_block'] = df.apply(lambda r: area_block(r['longitude'], r['latitude']), axis=1)

    lon_shift = df['longitude'].shift().fillna(df['longitude'].iloc[0])
    lat_shift = df['latitude'].shift().fillna(df['latitude'].iloc[0])
    df['distance'] = [
        haversine(lo1, la1, lo2, la2)
        for lo1, la1, lo2, la2 in zip(df['longitude'], df['latitude'], lon_shift, lat_shift)
    ]
    # Match the boilerplate: speed = distance / time_diff * 3600 / 60
    with np.errstate(divide='ignore', invalid='ignore'):
        speed = df['distance'].to_numpy() / np.where(df['time_diff'] > 0, df['time_diff'], np.nan) * 3600.0 / 60.0
    df['speed'] = speed

    df = df.iloc[1:].copy()  # drop the first row (zero diffs)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=['distance', 'speed'])

    feats = df[['distance', 'speed', 'status', 'time_code', 'is_workday', 'area_block']].to_numpy(dtype=np.float32)
    return feats


def slice_trajectory(feats, seq_len=SEQUENCE_LENGTH, min_real=50):
    out = []
    pad_row = np.full(feats.shape[1], PAD_VALUE, dtype=np.float32)
    i = 0
    while i < len(feats):
        chunk = feats[i:i + seq_len]
        if len(chunk) == seq_len:
            out.append(chunk)
            i += seq_len
        elif len(chunk) >= min_real:
            pad = np.tile(pad_row, (seq_len - len(chunk), 1))
            out.append(np.concatenate([chunk, pad], axis=0))
            break
        else:
            break
    return out


def detect_has_plate(traj_dict):
    for k, v in traj_dict.items():
        if not v:
            continue
        for traj in v:
            if traj is None or len(traj) == 0:
                continue
            return len(traj[0]) == 6
        return True
    return True


def find_pickle(name):
    here = os.path.dirname(os.path.realpath(__file__))
    for c in [os.path.join(here, name), os.path.join(here, 'data', name)]:
        if os.path.isfile(c):
            return c
    return os.path.join(here, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=None,
                        help='Path to raw pickle (default: train_data.pkl in ./ or ./data/)')
    parser.add_argument('--output', default=None,
                        help='Path to write feature pickle (default: train400_feature_all.pkl in ./)')
    parser.add_argument('--seq_len', type=int, default=SEQUENCE_LENGTH)
    args = parser.parse_args()

    here = os.path.dirname(os.path.realpath(__file__))
    in_path = args.input or find_pickle('train_data.pkl')
    out_path = args.output or os.path.join(here, 'train400_feature_all.pkl')
    if not os.path.isfile(in_path):
        raise FileNotFoundError(f"input pickle not found: {in_path}")

    with open(in_path, 'rb') as f:
        traj_dict = pickle.load(f)
    has_plate = detect_has_plate(traj_dict)
    print(f"[extract_feature] input={in_path}  has_plate={has_plate}  drivers={len(traj_dict)}")

    out = {}
    n_windows = 0
    for k in tqdm(list(traj_dict.keys())):
        slices = []
        for traj in traj_dict[k]:
            try:
                feats = feature_engineer_one(traj, has_plate)
                if feats is None or len(feats) < 5:
                    continue
                slices.extend(slice_trajectory(feats, args.seq_len))
            except Exception as e:
                print(f"  [warn] driver {k}: {e}")
                continue
        if slices:
            out[k] = slices
            n_windows += len(slices)

    out_dir = os.path.dirname(out_path) or '.'
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(out, f)
    print(f"[extract_feature] saved {n_windows} windows for {len(out)} drivers -> {out_path}")


if __name__ == '__main__':
    main()

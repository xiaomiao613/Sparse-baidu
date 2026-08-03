"""
Quick sanity-check for BaiduGT PKL index.

Usage:
  python tools/test_pkl_loading.py --pkl-file data/baiduGT/baidugt_train_infos.pkl
"""

import argparse
import os.path as osp
import pickle


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pkl-file", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    if not osp.exists(args.pkl_file):
        raise FileNotFoundError(args.pkl_file)
    with open(args.pkl_file, "rb") as f:
        data = pickle.load(f)

    for k in ("data_infos", "fragment_camera_configs", "fragment_plate"):
        if k not in data:
            raise KeyError(f"missing key: {k}")

    n = len(data["data_infos"])
    meta = data.get("metadata", {}) or {}
    print(f"✅ keys ok, samples={n}")
    print(f"   ref_frame={meta.get('ref_frame')}")
    print(f"   cam_list={meta.get('cam_list')}")

    if n:
        s0 = data["data_infos"][0]
        print("   first sample keys:", sorted(list(s0.keys()))[:20])
        if "annos" in s0:
            ann = s0["annos"]
            print(
                "   annos boxes/names/track_ids:",
                len(ann.get("boxes", [])),
                len(ann.get("names", [])),
                len(ann.get("track_ids", [])),
            )


if __name__ == "__main__":
    main()


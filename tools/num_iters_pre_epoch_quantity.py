"""
读取百度数据集 PKL 文件，输出样本数量。

使用示例：
    python tools/num_iters_pre_epoch_quantity.py tools/data/baiduGT/baidugt_train_infos.pkl
    python tools/num_iters_pre_epoch_quantity.py tools/data/baiduGT/baidugt_val_infos.pkl
"""

import argparse
import pickle


def main():
    parser = argparse.ArgumentParser(description="查看 PKL 文件的样本数量")
    parser.add_argument("pkl_files", nargs="+", help="一个或多个 PKL 文件路径")
    args = parser.parse_args()

    for pkl_file in args.pkl_files:
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
        num_samples = len(data.get("data_infos", []))
        print(f"{pkl_file}: {num_samples} 个样本")


if __name__ == "__main__":
    main()

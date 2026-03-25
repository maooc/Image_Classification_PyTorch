#!/usr/bin/env python3
"""训练脚本包装器，自动处理输出目录存在的问题"""

import os
import sys
import shutil
import subprocess

def main():
    # 获取命令行参数
    args = sys.argv[1:]
    
    # 查找 log_dir 参数
    log_dir = "image_classification_ConvNet"
    for i, arg in enumerate(args):
        if arg == "--log_dir" and i + 1 < len(args):
            log_dir = args[i + 1]
            break
    
    # 如果目录存在，自动添加时间戳后缀
    if os.path.isdir(log_dir):
        import time
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        new_log_dir = f"{log_dir}_{timestamp}"
        print(f"目录 {log_dir} 已存在，自动重命名为 {new_log_dir}")
        
        # 替换参数中的 log_dir
        for i, arg in enumerate(args):
            if arg == "--log_dir" and i + 1 < len(args):
                args[i + 1] = new_log_dir
                break
        else:
            # 如果没有找到 log_dir 参数，添加它
            args.extend(["--log_dir", new_log_dir])
    
    # 执行原始训练脚本
    cmd = [sys.executable, "train.py"] + args
    print(f"执行命令: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()

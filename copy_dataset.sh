#!/bin/bash

# 定义源目录和目标目录
SOURCE_DIR="/work/nvme/bgpb/part1"
TARGET_DIR="/tmp/p"
DEBUG=false

# 检查目标目录是否存在，如果不存在可以选择创建（unsquashfs通常会自动创建，但确保万无一失）
mkdir -p "$TARGET_DIR"

# 遍历源目录下的所有 .sqfs 文件
for file in "$SOURCE_DIR"/*.sqfs; do
    # 确保文件真实存在（防止目录下没有sqfs文件时出错）
    if [ -f "$file" ]; then
        echo "开始解压: $file"
        unsquashfs -f -d "$TARGET_DIR" "$file"

        # 检查上一条命令是否执行成功
        if [ $? -eq 0 ]; then
            echo "解压成功: $file"
        else
            echo "解压失败: $file"
        fi
        echo "-----------------------"

        if [ "$DEBUG" = true ]; then
            echo "DEBUG: 只解压一个文件，退出循环。"
            break
        fi
    else
        echo "在 $SOURCE_DIR 中没有找到 .sqfs 文件。"
    fi
done

echo "所有解压任务执行完毕。"
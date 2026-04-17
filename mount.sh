#!/bin/bash

# 获取传入的目标文件夹路径，如果没有传入参数，则默认使用当前目录
TARGET_DIR="${1:-.}"

# 获取传入的挂载父目录路径，如果没有传入，则默认与目标文件夹相同
MOUNT_BASE_DIR="${2:-$TARGET_DIR}"

# 1. 检查环境：确保 squashfuse 已安装
if ! command -v squashfuse &> /dev/null; then
    echo "❌ 错误: 未找到 squashfuse 命令。请确保它已安装并添加到了环境变量中。"
    exit 1
fi

# 2. 检查目标目录是否存在
if [ ! -d "$TARGET_DIR" ]; then
    echo "❌ 错误: 找不到指定的文件夹 -> $TARGET_DIR"
    exit 1
fi

# 开启 nullglob，防止文件夹里没有 sqfs 文件时把 "*.sqfs" 当作普通字符串处理
shopt -s nullglob

# 3. 遍历并处理所有 .sqfs 文件
sqfs_files=("$TARGET_DIR"/*.sqfs)

if [ ${#sqfs_files[@]} -eq 0 ]; then
    echo "⚠️ 在 $TARGET_DIR 中没有找到任何 .sqfs 文件。"
    exit 0
fi

for file in "${sqfs_files[@]}"; do
    # 提取纯文件名（去掉路径和 .sqfs 后缀）
    base_name=$(basename "$file" .sqfs)
    
    # 设定挂载点目录（使用自定义的挂载大文件夹路径）
    mount_point="$MOUNT_BASE_DIR/$base_name"

    # 创建同名文件夹（如果已经存在则不会报错，且会自动创建缺失的父级目录）
    mkdir -p "$mount_point"

    # 检查该文件夹是否已经被挂载了东西，防止重复挂载
    if mountpoint -q "$mount_point"; then
        echo "⏭️ 跳过: $mount_point 已经是一个挂载点。"
        continue
    fi

    # 执行挂载操作
    echo "正在挂载 $file -> $mount_point ..."
    squashfuse "$file" "$mount_point"

    # 检查上一条挂载命令是否成功执行
    if [ $? -eq 0 ]; then
        echo "✅ 成功挂载: $base_name"
    else
        echo "❌ 挂载失败: $base_name"
    fi
done

echo "🎉 所有操作完成！"
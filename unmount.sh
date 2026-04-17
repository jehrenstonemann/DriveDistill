#!/bin/bash

# 获取传入的目标文件夹路径（即包含挂载点的大文件夹），默认使用当前目录
TARGET_DIR="${1:-.}"

# 检查目标目录是否存在
if [ ! -d "$TARGET_DIR" ]; then
    echo "❌ 错误: 找不到指定的文件夹 -> $TARGET_DIR"
    exit 1
fi

echo "🔍 开始扫描 $TARGET_DIR 中的挂载点..."

# 开启 nullglob，防止没有子目录时发生路径解析异常
shopt -s nullglob

# 遍历目标文件夹下的所有子目录
for dir in "$TARGET_DIR"/*/; do
    # 去除路径末尾的斜杠，方便后续处理和美化输出
    dir=${dir%/}

    # 检查该目录是否为一个挂载点
    if mountpoint -q "$dir"; then
        echo "正在卸载: $dir ..."
        
        # squashfuse 是 FUSE 文件系统，普通用户优先使用 fusermount -u 卸载
        # 如果失败或环境不同，则回退尝试使用普通 umount 命令
        if fusermount -u "$dir" 2>/dev/null || umount "$dir" 2>/dev/null; then
            echo "✅ 成功卸载: $dir"
            
            # 卸载成功后，尝试删除该文件夹
            # rmdir 只能删除空文件夹，如果里面还有其他未卸载的文件，它会自动失败，这是一种安全机制
            if rmdir "$dir" 2>/dev/null; then
                echo "🗑️ 已清理空文件夹: $dir"
            fi
        else
            echo "❌ 卸载失败: $dir (可能目录正在被使用，或者权限不足)"
        fi
    fi
done

echo "🎉 卸载清理操作完成！"
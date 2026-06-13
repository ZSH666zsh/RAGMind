import os

def print_directory_tree(startpath, output_file="structure-backend.txt"):
    with open(output_file, "w", encoding="utf-8") as f:
        for root, dirs, files in os.walk(startpath):
            level = root.replace(startpath, '').count(os.sep)
            indent = '│   ' * (level - 1) + '├── ' if level > 0 else ''
            f.write(f'{indent}{os.path.basename(root)}/\n')
            subindent = '│   ' * level + '├── '
            for file in files:
                f.write(f'{subindent}{file}\n')

# 使用示例（修改为你自己的路径）
print_directory_tree(r"D:\ZSHProject\AI\ZSH_AI_IternshipProgram\scholar-rag-main\backend")
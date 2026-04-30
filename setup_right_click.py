"""自动生成右键菜单注册表文件并导入"""
import os
import sys
import subprocess
import shutil

def find_pythonw():
    """查找 pythonw.exe 路径"""
    python_dir = os.path.dirname(sys.executable)
    pythonw = os.path.join(python_dir, "pythonw.exe")
    if os.path.exists(pythonw):
        return pythonw
    # 尝试用 where 命令查找
    try:
        result = subprocess.run(["where", "pythonw"], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip().split("\n")[0]
    except:
        pass
    return None

def generate_reg(script_dir, pythonw_path):
    """生成 .reg 文件内容"""
    icon_path = os.path.join(script_dir, "assets", "edsr_icon.ico").replace("\\", "\\\\")
    script_path = os.path.join(script_dir, "EDSR_GUI_Perfect.py").replace("\\", "\\\\")
    python_path = pythonw_path.replace("\\", "\\\\")

    extensions = [".png", ".jpg", ".jpeg", ".bmp"]
    lines = ["Windows Registry Editor Version 5.00", ""]

    for ext in extensions:
        lines.append(f"; 为{ext.upper()[1:]}图片添加右键菜单")
        lines.append(f'[HKEY_CLASSES_ROOT\\SystemFileAssociations\\{ext}\\shell\\EDSR处理]')
        lines.append(f'@="用EDSR AI增强"')
        lines.append(f'"Icon"="{icon_path}"')
        lines.append("")
        lines.append(f'[HKEY_CLASSES_ROOT\\SystemFileAssociations\\{ext}\\shell\\EDSR处理\\command]')
        lines.append(f'@="\\"{python_path}\\" \\"{script_path}\\" \\"%1\\""')
        lines.append("")

    return "\n".join(lines)

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pythonw_path = find_pythonw()

    if not pythonw_path:
        print("错误: 找不到 pythonw.exe")
        print("请确保 Python 已正确安装并在 PATH 中")
        sys.exit(1)

    print(f"项目目录: {script_dir}")
    print(f"Python路径: {pythonw_path}")

    # 生成 .reg 文件
    reg_content = generate_reg(script_dir, pythonw_path)
    reg_path = os.path.join(script_dir, "更新右键菜单_自动生成.reg")

    with open(reg_path, "w", encoding="utf-8") as f:
        f.write(reg_content)

    print(f"\n✓ 已生成注册表文件: {reg_path}")

    # 询问是否导入
    print("\n是否立即导入到注册表？")
    choice = input("输入 y 确认，其他键取消: ").strip().lower()

    if choice == "y":
        try:
            subprocess.run(["reg", "import", reg_path], check=True)
            print("✓ 注册表导入成功！右键菜单已添加。")
        except subprocess.CalledProcessError:
            print("✗ 导入失败，请以管理员身份运行此脚本。")
    else:
        print("已取消。你可以手动双击 .reg 文件导入。")

if __name__ == "__main__":
    main()

# 台球单杆动作分析

Windows 本地应用，支持上传单杆视频、自动建议触球帧、手动校正、球杆跟踪和击球前后偏移分析。回放支持慢放、逐帧、跳到触球帧以及与曲线联动。

## 第一次安装

1. 在 Windows 64 位电脑上安装 Anaconda 或 Miniconda。
2. 通过 GitHub 克隆仓库的 main 分支，或选择 **Code → Download ZIP** 并解压。
3. 打开 Anaconda Prompt，进入解压或克隆后的目录，执行 setup.cmd。
4. 双击 **启动台球分析.cmd**，打开本地网页。也可以访问 [本地分析页](http://127.0.0.1:8501/)。

如果 Conda 装在自定义位置，可以在 PowerShell 里显式传路径，例如：

    powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -CondaExe "D:\Anaconda\Scripts\conda.exe"

安装脚本按锁文件创建项目内的 .conda 环境，使用 Python 3.12.16 和固定版本的视觉、数据及界面库，并安装准确的 FFmpeg 9.1 Essentials 构建。脚本会校验安装包、可执行文件和四个样例的 SHA-256。首次安装需要联网。

## 验证

1. 确认页面能在「试拍样例」中看到 A003、A004、A007 和微信正面四段视频。
2. 选 A003，点击「自动找触球帧」，看母球最后一帧静止画面，确认后点击「开始分析」。
3. 在结果页检查回放、两条偏移曲线、逐帧按钮和 MP4/CSV 下载。

## 获取更新

用 Git 克隆的队友在项目目录执行 git pull --ff-only，或从 main 重新下载 ZIP。依赖锁更新时再运行 setup.cmd。

项目源码、Streamlit 配置和四段试拍直接随仓库下载。Python 环境和 FFmpeg 可执行文件由安装脚本在本机恢复，原始视频的像素量值适合同一机位对比。

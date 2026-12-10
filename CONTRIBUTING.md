# 贡献指南（Contributing Guide）

欢迎为 `jioru-ai2di` 提交 Bug 报告、文档改进与功能 Pull Request！

## 1. 开发环境准备

前置要求：
- Python 3.9+
- `ffmpeg` 与 `ffprobe`（macOS: `brew install ffmpeg`，Ubuntu/Debian: `sudo apt install ffmpeg`）
- （可选，Apple Silicon macOS Metal 加速）Xcode Command Line Tools（`xcode-select --install`）

```bash
pip install -e .
python3 -m unittest discover -s tests -v
```

## 2. Apple Metal 后端说明

- 请勿向仓库提交预编译的 `*.dylib` / `*.metallib` / `*.air` 二进制文件。
- 仅修改 `jioru_ai2di/metal/kernels.metal` 与 `jioru_ai2di/metal/metal_engine.mm`；运行测试时 `metal_backend.py` 会自动根据源码 SHA-256 哈希在本机缓存目录即时编译并加载。
- 涉及色彩或精修算法变更时，请在 Apple Silicon 机器上同步运行 `TestMetalBackend`，确保 CPU 与 Metal GPU 保持数值等价。

## 3. 知识产权与开源合规红线（必读）

为了保障本项目的长期开源合规性，所有 PR 必须满足以下要求：

1. **仅接受原创代码或基于公开国际标准 / 学术论文 / 厂商公开发布白皮书的数学实现**。
2. **严禁**提交任何来自闭源软件逆向工程、反编译、未公开 SDK 或商业 LUT 提取的常数、代码片段或符号命名。
3. 新增色彩空间、传递函数或色彩映射算法时，必须在注释与 `THIRD_PARTY_NOTICES.md` 中注明权威公开标准或白皮书出处。
4. 严禁在提交中包含个人敏感信息、本机绝对路径、私有密钥或受版权保护的商业测试视频素材（测试视频应通过代码合成生成）。

## 4. 提交规范

- 保持单一 PR 职责清晰，并附带相应的单元测试；
- 提交前请确保全套 `unittest` 通过且 `git status` 中不含临时媒体文件与编译产物。

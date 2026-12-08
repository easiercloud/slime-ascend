# slime-ascend 补丁目录

本目录包含 slime-ascend 相对于上游 THUDM/slime 的所有改动，按性质分类。

## 目录结构

```
patches/
├── npu-compat/       # NPU 硬件差异性适配（永久性）
├── upstream-fixes/   # 上游 bug 的临时 workaround（预期上游修复后删除）
├── features/         # slime-ascend 维护的功能扩展（例如 FSDPTurbo 后端）
├── third_party/      # 外部依赖的固定版本补丁
├── features/         # 可选功能补丁
├── recipe/           # 特定模型和依赖版本组合的专用补丁
└── MANIFEST.toml     # 补丁清单和元数据
```

## 补丁分类

### npu-compat/ - NPU 硬件兼容性适配

**特点**：
- 永久性维护
- 与上游版本无关的硬件差异
- 主要涉及设备标识、环境变量、资源分配

**示例**：
- Ray 资源分配从 `num-gpus` 到 NPU 资源
- 环境变量从 `CUDA_VISIBLE_DEVICES` 到 `ASCEND_RT_VISIBLE_DEVICES`
- 设备同步从 `torch.cuda` 到 `torch.npu`

### upstream-fixes/ - 上游临时修复

**特点**：
- 临时性维护
- 预期上游修复后删除
- 包含模型支持扩展、bug 修复等

**示例**：
- `model_provider.patch` - 扩展模型支持

**维护策略**：
- 每次同步上游时检查是否已修复
- 已修复的补丁从此目录删除
- 在 `MANIFEST.toml` 中跟踪上游 issue

## 应用补丁

补丁由 `build.sh` 自动应用：

```bash
# 构建流程
./build.sh
```

构建脚本先校验 MANIFEST 中所有补丁文件及 SHA256；缺失或不匹配时在重置 submodule 前失败。

构建脚本会：
1. Checkout `slime` submodule 到指定 commit
2. 按 `npu-compat` → `upstream-fixes` → `features` 分类顺序，分类内按 `MANIFEST.toml` 顺序使用 `git am` 应用补丁
3. 生成可用的 slime-ascend

## 维护补丁

### 添加新补丁

功能扩展使用 `features/`，硬件兼容使用 `npu-compat/`。FSDPTurbo 的入口、
Actor 通过最终功能补丁交付，开发验收工具和测试外置；环境安装、运行示例和用户文档在外层仓库维护。
第三方依赖保持固定版本，需要修改其源码时才添加 `third_party/` 补丁。
构建会清理子模块工作区；开发时应先保存改动，并在独立目录回放验证。

```bash
# 1. 在 slime 工作区中修改并提交文件
cd slime
# ... 修改代码 ...
git add <files>
git commit -s -m "[Ascend] describe the change"
git format-patch -1 HEAD --stdout > ../patches/npu-compat/new_feature.patch

# 2. 更新 MANIFEST.toml
# 追加 [[patches]] 条目并登记稳定 ID、issue、base commit 和 SHA256
```

### 更新现有补丁

```bash
# 1. 应用所有补丁到 slime
./build.sh

# 2. 修改原补丁对应的提交并提交
cd slime
# ... 修改代码 ...
git add <files>
git commit --amend

# 3. 重新生成补丁
git format-patch -1 HEAD --stdout > ../patches/npu-compat/existing.patch
```

### 同步上游

```bash
# CI 会自动执行，也可手动测试
cd slime
git fetch origin
git checkout <upstream-commit>  # 目标版本

# 尝试应用补丁
cd ..
./build.sh

# 解决冲突并更新补丁
```

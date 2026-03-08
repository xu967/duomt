# 使用 Git 管理并上传代码

## 一、选择要管理的目录

- **只管理 MutilModel 项目**：在 `MutilModel_3871538535` 目录下执行下面的命令（推荐，项目已有 `.gitignore`）。
- **管理整个 d:\26_3_2**：在 `d:\26_3_2` 下执行（若根目录没有 `.gitignore`，可先复制一份或新建）。

下面以 **在 MutilModel_3871538535 目录下** 为例。

---

## 二、本地初始化并首次提交

在 PowerShell 中执行（逐行或整段复制均可）：

```powershell
# 进入项目目录
cd "d:\26_3_2\MutilModel-3871538535\MutilModel_3871538535"

# 初始化 Git 仓库
git init

# 查看当前状态（会列出将被跟踪/忽略的文件）
git status

# 添加所有文件（.gitignore 中已配置的会自动忽略）
git add .

# 首次提交
git commit -m "Initial commit: MutilModel project"
```

---

## 三、在远程创建仓库并推送

### 使用 GitHub

1. 打开 [https://github.com/new](https://github.com/new)，新建一个仓库（例如 `MutilModel`）。
2. **不要**勾选 “Add a README”等初始化选项，保持空仓库。
3. 在本地项目目录执行：

```powershell
# 添加远程仓库（把 YOUR_USERNAME 和 YOUR_REPO 换成你的用户名和仓库名）
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git

# 主分支命名为 main（若 GitHub 已默认 main）
git branch -M main

# 推送到远程
git push -u origin main
```

若使用 **SSH**：

```powershell
git remote add origin git@github.com:YOUR_USERNAME/YOUR_REPO.git
git branch -M main
git push -u origin main
```

### 使用 Gitee（码云）

1. 在 [https://gitee.com](https://gitee.com) 新建仓库。
2. 在项目目录执行：

```powershell
git remote add origin https://gitee.com/YOUR_USERNAME/YOUR_REPO.git
git branch -M main
git push -u origin main
```

---

## 四、日常使用

| 操作           | 命令 |
|----------------|------|
| 查看状态       | `git status` |
| 添加修改       | `git add .` 或 `git add 具体文件` |
| 提交           | `git commit -m "说明"` |
| 推送到远程     | `git push` |
| 拉取远程更新   | `git pull` |
| 查看远程地址   | `git remote -v` |

---

## 五、若尚未配置 Git 用户信息

首次使用 Git 时建议先配置（只需做一次）：

```powershell
git config --global user.name "你的名字"
git config --global user.email "你的邮箱@example.com"
```

邮箱建议与 GitHub/Gitee 账号一致，便于识别提交者。

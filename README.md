# 农识慧诊 — 作物病害识别与农技知识辅助系统

AI 辅助制作 · 原型 v0.1.0。番茄叶片辅助观察、农技资料检索、诊断记录与人工复核。

## 功能与诚实边界
- 自适应中文界面，图片校验、旋转与压缩、删除 EXIF；不持久保存原始照片。
- 接入兼容 Chat Completions 格式的多模态模型，支持疑似早疫病、晚疫病、斑枯病及未知类别。
- 模型未配置时返回“无法确定/待人工复核”，不伪造分类或准确率。
- 内置知识条目为**团队编写、未审核教学示例**，检索返回原文，不声称权威农业建议。
- SQLite 保存观察结果、症状与复核反馈，支持删除；在线服务必须设置访问令牌。
- 没有专用训练模型权重、田间验证准确率、真实专家审核或竞赛获奖承诺。

## 本地启动
Python 3.12+。Windows: 运行 `powershell -ExecutionPolicy Bypass -File .\start.ps1`。

Linux/macOS:
```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
打开 http://127.0.0.1:8000 。未配置模型也可检索资料、上传转人工复核、保存和反馈。

## 在线模型配置
复制 `.env.example` 为 `.env`，填写 `VISION_BASE_URL`（例如提供商的 HTTPS /v1 根地址）、`VISION_API_KEY`、`VISION_MODEL`。模型须支持 image_url 图像输入与 JSON 指令。
Docker 和 Windows 脚本读取 .env；Linux 启动前须通过可信方式将这些变量导入进程环境。
设置 `APP_TOKEN`，在页面“设置访问令牌”输入同一令牌。API 密钥仅保存在服务端。
接口输出的 high/medium/low 是模型自述，不是经过校准的病害概率。用户勾选说明后才发起分析。

## Docker
```sh
cp .env.example .env
# 修改 APP_TOKEN 和模型配置；仅检索时模型配置可留空
 docker compose up --build -d
```
默认仅监听本机 8000 端口。公网部署需 HTTPS 反向代理、强令牌、请求限流与数据保留策略。SQLite 适用于单实例原型；多用户生产系统需独立账号权限和数据库迁移。

## 测试
```sh
pip install -r requirements-dev.txt
python -m pytest -q
```
CI 会运行 API 集成测试。交互文档：/docs。

## 项目结构
app/main.py API、识别适配、检索与持久化；app/static/ 前端；data/knowledge.json 可替换知识资料；tests/ 验证；docs/ 参赛与迭代方案。

## 参赛说明
本项目为源码及可运行原型，不等于完成 iCAN 指定平台作品发布或报名。AI 无代码智能体挑战赛需按官网当期要求，在秒哒/DuMate 等规定平台完成作品和链接发布。可将本项目的 API 接入平台（以平台支持及赛规允许为前提），或在平台重建关键流程。当前未确认跨平台接入可被比赛接受。

## 许可与数据
代码使用 MIT License；不包含第三方训练图片或权重。知识条目须经过植物保护老师审核后才用于生产建议。照片发送到配置的模型供应商，服从其隐私条款。

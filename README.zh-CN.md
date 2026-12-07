# Context Anchor (`agy-context-anchor`)

[English](./README.md) | 简体中文

**Context Anchor** 是面向 **Google Antigravity**（桌面端 App、CLI 与 IDE）的本地生命周期钩子插件，用于在会话执行 `/compact` 或触发自动上下文压缩后，自动从本地存储静默恢复当前有效分支的用户提问与模型正式回复，不在用户项目工作区内生成交接文档。

---

## 背景与问题成因

当 Google Antigravity 会话的总输入接近约 `500,000` Tokens 上限（或用户主动输入 `/compact`）时，宿主会将此前历史替换为一条固定八段式结构的系统 `CHECKPOINT` 摘要（通常约 `4,000–7,000` Tokens，侧重任务进度与近期报错记录）。

对本机压缩会话日志（`transcript_full.jsonl`）的实测统计表明，长会话的上下文占用具有明显的不对称性：
- 压缩前 `90%` 以上的 Token 通常由中间步骤的 `tool_calls` 参数与 `GENERIC` 工具原始输出（文件读取、终端日志、检索结果）占用；
- 真正决定任务方向的用户消息（`USER_INPUT`）与模型正式回复（`PLANNER_RESPONSE.content`）在数十轮讨论中往往仅占数千至数万字符，但在单次低推理预算概括中容易丢失未定论的多方案权衡依据、已排除路径及早期约束条件。

由于 Antigravity 在压缩后仍完整保留本地追加写会话日志与单会话快照数据库，**Context Anchor** 通过 `PreInvocation` 钩子直接从本地有效分支提取纯净对话原文，作为历史参考引文补注回模型输入，与系统内置的 `CHECKPOINT` 执行摘要形成互补。

---

## 核心机制

1. **尾部字节增量检测与单次交付去重**
   - 通过 `hooks.json` 挂载单一 `PreInvocation` 命令钩子。平时未发生压缩时仅读取 `transcript.jsonl` 新增尾部字节，毫秒级返回 `{}`。
   - 以 `(step_index, 归一化UTC时间戳, 归一化核心摘要哈希)` 唯一标识每次压缩事件，并在重建后的当前有效分支上直接校验 `<SYSTEM_MESSAGE>` 内的首部标记（自动剥离宿主注入的 `PreInvocation` 归属说明行，兼容同一回合内动态递增的 `initialNumSteps`）。
   - 自动识别正在执行中的 `/compact` 命令当轮并跳过前置注入，确保恢复内容在摘要生成之后而非之前注入。

2. **工具噪声剥离与围栏闭合的多段 UTF-8 分块**
   - 仅提取显式用户输入（`USER_INPUT` 且 `source == "USER_EXPLICIT"`，剥离 `<USER_REQUEST>` 与 `<ADDITIONAL_METADATA>` 等外层宿主包装标签，保留用户消息内部的 XML 内容）与模型正式回复（`PLANNER_RESPONSE.content`）。
   - 自动排除 `GENERIC` 工具输出、`tool_calls` 调用参数、历史 `/compact` 命令、历史 `SYSTEM_MESSAGE`（防止多次压缩后恢复包叠加膨胀）以及服务端生成的英文思考摘要（`thinking`）。
   - 当恢复文本超过 `40,000` UTF-8 字节时，自动按单步上限切分为多条 `injectSteps`（`part=1/N .. N/N`），并在分块边界自动闭合与重开 Markdown 代码围栏，规避宿主单步约 `46,080` 字节的 `SYSTEM_MESSAGE` 尾部截断限制。

3. **`180,000` 字符三区确定性预算裁剪**
   - 压缩前累计有效对话未超出 `180,000` 字符默认上限时，全部问答原文不作截断完整保留（若仅因包含超过 `48,000` 字符的单条超长粘贴文本导致超预算，则先仅对该单条超长消息做带 `inspect` 偏移量的截取，保留全部轮次并如实标注）。
   - 经历多次压缩的超长会话仍超出预算时，不调用外部模型二次改写，按确定性三区规则分配配额：
     1. **近期完整对话区（基础配额 `72%` + 首部与中部结余）**：从压缩点向前倒推，逐轮完整保留近期对话；
     2. **首部初始背景区（最多保留开篇 `Turn 1–2`，上限 `8%` / `14,000` 字符）**：保留会话起点语境，并显式声明冲突时以近期指令为准；
     3. **中部结构摘录与区间归档区（约 `20%`）**：将围栏代码块折叠为 `[Code block: <lang>, <N> lines]`，提取各级标题、分点选项首句及首尾段落（当下一轮用户发言为简短指代回复时自动上调摘录配额），超出配额的更早期轮次按 `[Turn A - Turn B Range Archive]` 合并为区间目录。

4. **有效分支按字段只读回查（`context-anchor-inspect`）**
   - 内置 `context-anchor-inspect` 技能（`skills/context-anchor-inspect/SKILL.md`）与 `inspect` 命令行子命令，支持按 `--step`、`--digest`、`--offset`、`--limit` 分页读取单条有效分支正文切片，或按 `--list --from-step --to-step` 列出归档区间目录，避免对 `transcript_full.jsonl` 直接调用 `read_file` 把单行内数万字符的工具参数或已撤销分支一并读回上下文。

5. **回退、多代分叉与侧边问答谱系支持**
   - **`/rewind` 与界面 Revert / 重新编辑**：基于追加写日志重建活动步骤栈（并在新回合起点 `invocationNum == 0` 结合 `initialNumSteps` 识别尚未落盘的内存回退）。回退至压缩点前不注入冗余历史；回退至恢复包后自动去重；重新编辑压缩后首条提问自动补注。
   - **多代 `/fork`、`/btw` 侧边会话及 `/btw` 升级为主会话（`Continue as a New Conversation`）**：在显式 `BEGIN` 只读事务内读取当前会话自身独立的持久化快照库（`conversations/<conversationId>.db`），先与本地重叠步骤逐字比对校验 Protobuf 结构一致性，并仅对 `parent_references` 与 `conversation_parents` 中确认的祖先会话 UUID 执行定向归一化（不改动业务资源 UUID）。源会话在分叉后的修改、回退或删除不影响子会话恢复。
   - **子智能体隔离**：只读查询 `conversation_summaries.db`（`conversation_summaries` 与 `conversation_parents` 表），自动跳过子智能体会话以及在子智能体会话内部发起的 `/btw` 侧边问答。

---

## 环境要求

- **Google Antigravity**（桌面端 App `v2.32+` / `v2.36+`、CLI `v1.5+` 或 IDE）
- **Python 3.10+**（仅使用 Python 标准库，支持 **macOS**、**Linux** 与 **Windows**）

---

## 安装方式

### 方式一：直接克隆至 Antigravity 全局插件目录

**macOS / Linux：**

```bash
git clone https://github.com/Aice-Chen/agy-context-anchor.git ~/.gemini/config/plugins/context-anchor
```

**Windows（`PowerShell`）：**

```powershell
git clone https://github.com/Aice-Chen/agy-context-anchor.git "$HOME/.gemini/config/plugins/context-anchor"
```

### 方式二：克隆独立源码仓库并运行纯净安装脚本

若希望将开发仓库与全局运行目录分离（自动排除 `.git/`、`tests/` 与 `.github/`）：

```bash
git clone https://github.com/Aice-Chen/agy-context-anchor.git
cd agy-context-anchor
python3 scripts/install.py          # Windows PowerShell 使用: python scripts/install.py
```

校验或卸载已安装的运行目录：

```bash
python3 scripts/install.py --check
python3 scripts/install.py --uninstall
```

Antigravity 会自动发现 `~/.gemini/config/plugins/` 下的插件，从下一次模型调用起生效，无需重启客户端。可在界面 **Customizations → Installed → Context Anchor**（`customization://context-anchor`）中实时启用或停用。

---

## 配置参数与按字段回查命令

### 环境变量

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `CONTEXT_ANCHOR_MAX_CHARS` | `180000` | 单次组装恢复包的最大总字符预算（含首部说明与回查命令提示）。 |
| `PLUGIN_DATA` | *（由宿主自动注入）* | 宿主分配的插件持久化数据目录，用于存放各会话增量游标、互斥文件锁与 `logs/diagnostics.log`。 |
| `CONTEXT_ANCHOR_STATE_DIR` | `~/.gemini/config/plugin-data/context-anchor` | 未设置 `PLUGIN_DATA` 时（如独立命令行测试）的状态目录回退/覆盖路径。 |

### 手动运行只读回查 CLI

```bash
# 读取当前有效分支指定步骤的正文切片（不含工具输出与 thinking）
python3 -X utf8 ~/.gemini/config/plugins/context-anchor/scripts/context_anchor.py inspect \
  --conversation-id "<CONVERSATION_UUID>" \
  --step 42 \
  --digest "<12位摘要>" \
  --offset 0 \
  --limit 12000

# 列出归档步骤区间内的有效对话回合目录
python3 -X utf8 ~/.gemini/config/plugins/context-anchor/scripts/context_anchor.py inspect \
  --conversation-id "<CONVERSATION_UUID>" \
  --list \
  --from-step 0 \
  --to-step 120
```

---

## 已知宿主边界与兼容性说明

1. **手动 `/compact` 与回合中途自动压缩的时序差异**：
   - 手动执行 `/compact` 后，`CHECKPOINT` 在下一条用户提问开始前即已落盘，`PreInvocation(invocationNum=0)` 会在压缩后首步模型推理前直接完成恢复注入。
   - 回合中途触及约 `500k` 阈值触发自动压缩时，宿主先执行了当轮 `PreInvocation(invocationNum=0)`，随后才插入自动 `CHECKPOINT` 并发起首步推理。若该步调用了任何工具（工程任务的常见路径），紧接的 `PreInvocation(invocationNum=1)` 会在模型生成当轮正式回复前补齐全部恢复文本；若模型未调用工具即单步结束回复，恢复文本将在下一条用户消息的 `invocationNum=0` 前置注入。
2. **界面显示形态**：
   - 插件注入的 `systemMessage` 不设置 `metadata.user_markdown`，不会在对话界面弹出展开的状态卡片，仅在步骤流中显示为默认折叠的 `System Message` 行；不会在用户工作区或宿主 `.system_generated/` 日志目录内创建文件。
3. **宿主内部 SQLite 快照结构兼容性**：
   - `/fork` 与 `/btw` 的分叉前继承历史加载依赖读取宿主本地的 `conversations/<id>.db` 与 `conversation_summaries.db`。上述 SQLite 表与 Protobuf 字段编号属于宿主内部存储实现而非公开承诺接口；插件在读取继承记录前会先与本地重叠日志步骤做逐字自校验，若未来宿主版本变更内部结构，插件将自动放弃数据库拼接并在恢复包首部如实标注当前可确认的起始步号。

---

## 运行测试套件

```bash
python3 -X utf8 -m unittest discover -s tests -v
```

---

## 开源许可

本项目基于 [MIT License](./LICENSE) 开源发布。

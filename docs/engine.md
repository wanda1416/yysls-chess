# 外部引擎使用说明

残局助手有两种求解方式：

| 模式 | 说明 | 适合 |
|---|---|---|
| 内置求解 | 插件自带的规则层、将死搜索与子力兜底，装好即用 | 想零配置、只解有明显将死的残局 |
| 外部引擎 | 用你自己下载的 UCI/UCCI 引擎（如 Pikafish）出招 | 想真正下赢残功局（车炮对士象全这类） |

插件**不打包也不分发任何引擎**。引擎的下载、授权与合法性由你自行负责；插件只负责
按协议调用本机上的那个可执行文件。

[English version](engine.en.md)

---

## 一、下载哪个引擎

推荐 **Pikafish**（开源中国象棋引擎，GPL-3.0）：

- 发布页：<https://github.com/official-pikafish/Pikafish/releases>
- 每个版本只有一个压缩包（`.7z`），里面包含：
  - `Pikafish-Windows-x86-64-universal.exe`（通用版，运行时自动挑指令集）
  - `pikafish.nnue`（神经网络权重，约 48 MB）

也可用象眼（ElephantEye）等 UCCI 引擎，插件对两种协议都做了握手回落。

## 二、怎么装

1. 下载最新版 `.7z`，用 7-Zip 解压到一个固定目录，例如
   `C:\Users\<你>\Tools\pikafish\`
2. **确保 `pikafish.nnue` 与 exe 在同一个目录**，否则引擎会启动失败或直接报错
3. 不需要管理员权限，不需要改 PATH

## 三、在插件里怎么填

1. 打开 lvjiang 右侧「残局助手」页签
2. 点「外部引擎」，再点「浏览…」，选中那个 `.exe`
3. 需要它自己走棋时点「自动落子」
4. 「思考时间」默认 1200 ms；Pikafish 300 ms 就足以看清将死，可以按需调小
5. 点「开始」

路径与开关会记住，下次打开自动带出。

## 四、配置存在哪

```
<lvjiang>/config/session/yysls_chess/settings.json
```

```json
{
  "engine_path": "C:\\Users\\<你>\\Tools\\pikafish\\Pikafish-Windows-x86-64-universal.exe",
  "think_ms": 1200,
  "auto_mode": true,
  "engine_mode": true
}
```

用的是宿主的 `plugin_data_dir` 约定，换电脑或备份时把这个文件连同引擎目录一起带走即可。

## 五、排错

| 现象 | 原因与处理 |
|---|---|
| 点「开始」后提示「引擎启动失败」 | 路径填错、或 exe 被删除；重新浏览选择 |
| 提示「引擎没有响应（超时）」 | 缺少 `pikafish.nnue`，或引擎被杀软拦截 |
| 点「开始」后停顿两三秒才动 | 正常：首次要加载 48 MB 的 NNUE 权重 |
| 提示「落子没有生效」 | 引擎给的是不符合当前盘面的着法（多见于识别错子）；按提示人工确认盘面 |
| 走的棋很弱 | 确认统计行显示「求解器：外部引擎」；内置求解只有子力评估 |

## 六、协议细节

插件按以下流程与引擎交互（`go movetime` 即上面配置的思考时间）：

```
→ ucci            （无回应则回落 uci，Pikafish 属于后者）
← ucciok / uciok
→ position fen <局面>  <w|b> - - 0 1
→ go movetime <毫秒>
← info ... score cp N / score mate N
← bestmove <e4e5 形式的着法>
```

引擎报出 `score mate N` 时，界面会显示「N 步将死」。

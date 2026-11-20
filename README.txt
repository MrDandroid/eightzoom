八人桌 Zoom Mix · 决策审计试打版

先把 ZIP 完整解压。Windows x64 双击 Play-Zoom8-Audit.cmd，选座位即可。回车采用建议，输入动作编号改用自己的行动，q 退出。启动脚本会开启经过验证的河牌精确判断。在命令行省略 --exact-river-guard 即回到原策略。Windows 程序已交叉编译并检查格式和依赖，端到端实测在 Linux x64 完成。

Linux 从解压目录启动：
chmod +x pluribus-audited zoom8probe
./pluribus-audited zoom8-mix play --load zoom8-mix-trained.nrm --seat 4 --hands 50 --seed 113 --trace --exact-river-guard

桌规为 8 人、1/2/4、UTG 强制 straddle，无 ante。每席可带 50–300 原始 BB。默认抽水 5%，每手封顶 5BB，翻前结束免抽。试打程序在本地发牌。随包的 12 万手模型与上一版的权重完全一致。source=exact-river 表示穷举对手底牌后，跟或者弃对所有组合都有严格优势。在单挑河牌跟注即可结算、对手已全下且所有底池双方都有资格时检查。其余局面使用原策略。

审计结论
1. 翻前查遍 169 类手牌，UTG+1、CO、BTN 三位置和 50、100、200、300BB 四个等筹码深度。每个位置的未开池动作表在四档都一样；25 类牌在 UTG+1 入池却在 BTN 弃掉。100BB BTN JTs，固定后续打法，两组模拟对手下开到 5BB 相对弃牌分别高 2.03 和 4.98BB。150BB 的新牌序、QTs 和 J9s 在两组对手下也重现方向。具体开池尺寸、对真人的收益仍缺验证。原始网格和对照在 first/。
2. 三人看翻牌的 48 个局面中，13 个局面在四种合成设定中出现有依据的替代动作，11 个来自两种听牌。8 个新局面用于复核。跟注优于弃牌与加注优于跟注分别统计。在独立的暗三条范围测试中，A♠Q♠ 对 K♠8♠3♦、身后玩家弃牌且后两街过牌，面对 6BB 打入 18BB 底池，跟注相对弃牌高 1.28BB；面对 18BB 打入同一底池时低 4.89BB。试打版的翻前、翻牌策略继续供观察。详细记录在 flop/。
3. 河牌 14 个诊断加 12 个预留局面各自枚举 990 个组合。15 个能确定跟弃，原策略判错 3 个，试打修正全对；另 11 个仍按原策略处理。预留确认题 V07 在公共牌形成皇家同花顺时需跟 121BB，扣水后每人分回 147.75BB，跟注比弃牌多收 26.75BB。另一个锁定平分的局面跟注损失 0.25BB，应弃牌。河牌规则题经过刻意选取，不能用 3/26 推算真实错误率。
4. 守卫只修复确定可判的问题。翻牌与翻前的合成模拟差值不能标成精确答案。25,000 手随机筹码自我对局中，1,482 个河牌动作有 2 个由精确判定给出。这个计数包括与基础建议相同的判定。本轮不提供真人胜率结论。

复算
以下命令从解压目录执行，Python 3.10+。Windows 将 ./zoom8probe 换为 .\zoom8probe.exe。源代码分别在 candidate/ 与 probe/。
python river/river_audit.py --phase all --probe ./zoom8probe --model zoom8-mix-trained.nrm --exact-river-guard --verify-ranks --output river-check.json
python verification/confirm.py ./zoom8probe zoom8-mix-trained.nrm
python first/run_grid.py --probe ./zoom8probe --model zoom8-mix-trained.nrm --out reproduced-grid
翻前反事实对照还需 Rust 和 Cargo。先创建输出目录或交给脚本创建：
python first/run_reference.py --source candidate --out reproduced-first
python first/run_reference.py --source candidate --followup --out reproduced-followup
翻牌模拟还需支持 C++17 的 g++。设置 PROBE、MODEL 为本机探针和模型的绝对路径，执行 python flop/run.py 以及 python flop/run.py flop/holdout。执行会在对应目录重算并写入输出。flop/verify_oracle.py 提供独立牌力校验。每组原始条件、随机种子及筛选门槛随数据保存。

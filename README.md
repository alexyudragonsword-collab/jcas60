# jcas60

60 GHz 通感一体：在同一套 60 GHz 前端数字上，用通信波形（802.11ay 单载波的 Golay 训练场）做感知，和专用的 FMCW 雷达比——各自能做到什么、代价是什么。

本库的说法是“用 ay 波形做感知”，不作与 802.11bf 一致性有关的声称；感知帧逐项对过 spec_sources 里 802.11bf 的条目（取自工作组的公开文件），结果在示例输出的 §11。

```
pip install -e ".[test]"
python examples/00_comparison_table.py     # 对照表，约 70 s
python examples/01_receiver_and_window.py  # 表引出的十一个问题：限幅器、增益档、窗外的目标、快目标、粗 ADC、泄漏的时延、同一个本振、双站的频偏、距离窗、第二个目标、为感知设计的 TRN 波形，再加 #59 之后的三节（实测曲线拟合的膝部、TRN 子字段的两种长度、双站行所排的测量交换与旁边的两种排法），约 170 s
python examples/02_transmit_array.py       # 里程碑 1 第一步：N 个发射单元（λ/2 封装天线的 3.5 dBi）——EIRP 与回退、波束与方向数、扫一遍的空口时间、波束偏斜、单站的泄漏、单元增益的灵敏度，约 45 s
python examples/03_receive_array.py        # 里程碑 1 第二步：N 条接收链——三种花法在两种法规读法下的 SNR、合成与测角、泄漏进每条链、对泄漏置零（一条与两条泄漏路径、置零后的测角、训练格里的目标）、链间失配与测角、单元增益的灵敏度，约 210 s
python examples/04_scene.py                # 里程碑 2（场景）第 1 步：速度模糊——各行的不模糊速度、快目标在图上丢多少、TRN 场上包内判折了几次、两种包间隔的子帧、按折叠数对齐各包、各折叠假设的图上探测、各行按自己速度对齐的整张图；第 2 步：人按各部位摆成八个点；第 3 步：多径——目标旁边的墙、地板、身后的墙；约 270 s
pytest && ruff check src tests tools examples
```

结论（5 m 处的人体；前提与每个数的出处见 `cairn/comparison-table.md` 与示例输出）：

| | FMCW（fmcw_radar，10 dBi 子阵，36 dB 增益档） | ay，只用 L-CEF | ay，用 TRN 场 |
|---|---:|---:|---:|
| 距离分辨率 c/2B | 3.75 cm | 8.52 cm | 8.52 cm |
| 处理后的 −3 dB 宽 / 距离旁瓣（两边同一种 Hann 窗） | 5.34 cm / −32.2 dB | 10.19 cm / −27.3 dB | 同左 |
| EIRP（各按各的上限；ay 按通信限值） | 14 dBm | 22 dBm（单天线到不了 40 dBm） | 22 dBm |
| SNR | 43.0 dB | 29.6 dB | 44.4 dB（3 个 TRN 单元） |
| 干净的距离窗 | 15.0 m（IF 带宽） | 10.9 m | 21.8 m（TRN_BL = 256） |
| 占用的空口时间（30 帧/s） | 19.2 % | 1.16 % | 6.19 % |
| 接收 ADC | 10 MS/s × 12 bit | 3.52 GS/s × 2 路 | 同左 |
| 单站需要的收发隔离（灵敏度压低 1 dB） | —（泄漏在高通之外；不滤波时 30.9 dB） | 39.7 dB（ADC 定的；压缩 37.9、泄漏上的本振相噪 37.2 dB），查到 40 / 20 dB：40 dB 够，余 0.3 dB | 同左 |

按雷达限值读，ay 的 EIRP 是 20 dBm，SNR 各低 2 dB，空口时间的上界是 50 %；通信设备顺带感知适用哪一款，法规原文没有定论，对照表两种读法都出。

上表是单站（一台设备自发自收）。双站的行（两台设备，一发一收）按 spec_sources 里 802.11bf 条目的一次测量交换排：64 个带 TRN 场的 BRP 帧隔 SIFS 连发、对方回一个，空口时间 7.36 %，SNR 与单站相同，速度分辨 1.19 m/s（单站 0.39 m/s）——包不能拉开，一帧的探测只有 2.40 ms。

- 它是 [mmw60_trx](https://github.com/alexyudragonsword-collab/mmw60_trx)（通信链路）与 [fmcw_radar](https://github.com/alexyudragonsword-collab/fmcw_radar)（FMCW 雷达）的姊妹库；外部的数只从 [spec_sources](https://github.com/alexyudragonsword-collab/spec_sources) 进来，三者按完整 SHA vendor 在 `src/jcas60/vendor/`。
里程碑 2（场景）在做，第 1 步是速度模糊：B 行不模糊到 ±12.39 m/s，更快的目标折叠回来；在 TRN 场上包内就能判它折了几次（判错 1 % 要 17.89 dB，探测要 11.82 dB）；两种包间隔的子帧不模糊到 ±49.57 m/s。按折叠数把各包对齐、每个折叠假设各出一张图：快目标在自己那张图上把走动与包内转动拿回来（TRN 场 30 / 50 m/s 回来 2.37 / 7.49 dB），代价是搜 5 张图、所有目标的门限高 0.39–0.57 dB；L-CEF 靠各折叠走动不同也判得出折了几次（B 行判错 1 % 要 20.05 dB）。每一行再按自己的速度对齐（keystone）：门限代价不变，判错 1 % 降到 17.30 dB，判对折叠数的范围从探测距离的 64 % 到 75 %（C 行 51 % → 86 %）。第 2 步把表上那个 −10 dBsm 的点按实测占比分成头、躯干、腿八个点，腿按走路的实测速度动：最强一格（躯干加头）平均低 2.68 dB、还随相位拍，B 行 Pd 0.9 要多 5.51 dB，探测距离是按点算的 73 %（六名受试者 71–84 %）；A 行的距离格更细，CFAR 的训练格里有人自己的头和腿，门限抬 2.18 dB（只有闭式），合起来与 B 行差不到 1 dB；总 RCS 若取实测值（−6.86 … −1.37 dBsm）探测距离 ×1.19–1.62。第 3 步在表的目标旁边放一面光滑的墙（镜像法）：墙在旁 1.5 m（石膏板）时，经墙的像远 41.55 cm、−3.27 dB，是一个真的检测，目标走远后比目标还强（13.7 m 处 +2.81 dB）；墙离 0.5 m 时 B 行分不开两者，Pd 0.9 多要 8.75 dB（A 行 4.46 dB，只有闭式）；竖直极化下混凝土地板在 5 m 处看不见（−37.5 dB），13.7 m 处 B 行多要 1.13 dB；迎面 6 m 的墙比目标强 12.0–20.0 dB，相噪抬噪底 ≤ 0.019 dB。结论在 `cairn/scene.md`。

- 规则在 `AGENTS.md`，没做的在 `ROADMAP.md`，每轮的数字在 `cairn/LOG.md`。
- 上游的检出放在 `/home/user/<库>` 或用 `JCAS60_SIBLING_<库>` 指路后：`python tools/vendor_check.py --strict`、`python tools/upstream_report.py check --strict`、`python tools/fingerprint.py check`。

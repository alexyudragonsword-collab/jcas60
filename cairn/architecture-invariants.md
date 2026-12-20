---
type: project_topic
status: active
summary: "七条铁律各自的论证、实现位置与守护测试；里程碑 0 的边界（同一组数字而不是同一个对象；A 行不重算）。"
tags: [jcas60, invariants, tests, vendor]
contains: [decision, scope]
created: "2026-11-24"
updated: "2026-11-25"
related: [comparison-table.md]
authoring_mode: ai_generated
---

# 铁律 ↔ 实现位置 ↔ 守护测试

规矩照两个上游的写法定（mmw60_trx 与 fmcw_radar 的 `AGENTS.md`、`cairn/architecture-invariants.md`）：每条有测试，数字只按键读，vendor 是可校验的副本，指纹证明重构。

| # | 铁律 | 实现 | 守护测试 | 状态 |
|---|---|---|---|---|
| 1 | 外部数字只从 spec_sources 进来，带标签 | `sources.py`：vendored spec_sources 六张表 + 本库 `data/assumed.yaml`（`jcas60.*`，32 条，全 assumed）+ mmw60_trx 自己的表，用 spec_sources 的读取器合起来、同键报错；数以 `Num`（值、标签、引用）流动，`derive()` 标 derived 并带上输入里最弱的标签（`[derived/assumed]`）；每次读取进 `TRACE`，示例 §10 整份打印 | `test_laws.py::test_law1_every_reference_read_resolves_…`、`_the_three_tables_are_kept_apart_by_prefix`、`_own_entries_are_all_assumed_and_say_what_would_move`、`_grep_count_of_each_tag_equals_the_entries`、`_no_stray_numbers_in_the_code`（AST 扫本库代码里的数字字面量：`physconst.py` 之外只许一位有效数字的算术常数与列明的几个） | 守住 |
| 2 | 同一套前端数字 | `frontend.py::shared()` 是唯一读前端引用的地方，一个 frozen `FrontEnd` 实例经 `config.setup()` 交给预算、仿真、法规与表；PA 回退是一条规则 `max(0, P + G − 上限)`；阵列的单元增益也在这里读（`frontend.array_element` 只换两项天线增益，其余是同一个对象的）；本振是一个 vendored 的文件（`jcas60.lo_phase_noise#profile`：mmw60_trx 的 ×10 本振），`shared()` 读它的 L(f) 交给每一行，A 行读 fmcw_radar 对同一个文件的报告（2026-12-07 起 `radar_60g_subarray_g36_x10lo.yaml`：10 dBi 子阵、36 dB 增益档）；接收机的 NF 与带内压缩点读手册同一张 NF–增益图的同一个点（`rx60.radar_iwr6843_fig7_2#…@gain_db=36`），A 行的报告也是；距离窗两边同名（`jcas60.range_window` = A 行报告的 `radar.range_window`，2026-12-06 起）：`config.setup()` 读一次，闭式（`budget.pulse` / `range_cells` / `Link.range_loss_db`）与仿真（`Simulator.rx`）都从 setup 取 | `test_law2_one_front_end_instance_serves_every_row`（双站各行在 `Setup.bistatic` 这个视图上算：同一个前端实例、同样的场，只有包长与包间隔三个数不同）、`_row_a_ran_on_the_same_numbers`（A 行报告的 9 个输入逐项相等；规则给出的回退 = 报告的 8 dB）、`_front_end_numbers_are_read_in_one_module_only`、`_every_row_reads_one_lo_file_and_what_row_a_adds_to_it_is_in_the_table`（A 行的报告写的本振文件名就是本库读的那一个；它在上面多出来的——出 chirp 的 TDC / DCO 量化——在表里有名字、有数）、`_both_sides_read_range_through_one_window`（窗名三处相等；仿真器的接收滤波是匹配滤波乘这个窗、单位目标的峰仍是 1；每个 ay 行的窗损失 = 多普勒窗 + 距离窗）、`test_arrays.py::test_law2_the_arrays_front_end_is_the_tables_but_for_the_antenna_gains`、`_building_the_table_hands_out_no_second_generation_of_the_set_up`（建表为了让 trace 留下 setup、前端、场读过的引用，2026-12-11 之前是清它们的缓存，阵列缓存着的那份就成了上一代对象——数相同、`is` 不成立，测试文件换个次序就红；现在是把读数重放一遍 `table._retrace()`，对象不换）；限幅器的膝部按引用读 fmcw_radar 0.2.36 读的同一个条目（`jcas60.rx_rapp_p#knee` → `rx60.rx_moody2023_rapp_p#p_free_gain` = 1.618）：`test_studies.py::test_the_tables_knee_is_the_measured_receivers_the_one_fmcw_radar_reads`，以及 `test_table.py::test_row_as_leakage_is_the_leakage_reports_item_by_item`（不滤波时 A 行报告容许的泄漏比 B 行按压缩容许的少 0.99 dB——40 dB 档时 0.49 dB，两种情况都多出 A 的判据里 0.51 dB 的量化份额；B 用 p = 2 时差变成 +0.31 dB，变红） | 守住。本振的例外 2026-12-05 起变窄：各行同一个文件，A 行多一项出 chirp 的量化（1 MHz 处 −77.5 对 −98.5 dBc/Hz），表里标明；A 行的泄漏报告 2026-12-07 起在同一个本振上（测试核它的本振来源等于 A 行的）；两个引擎之差 2026-12-08 起读 A 行自己配置上的（+0.10 dB，按配置名找那一行；此前是 fmcw_radar 默认配置的 +0.05 dB，标着“不是 A 行的”）。**更正 2026-12-11**：“一个实例”在建表之后对阵列一度不成立（见左栏最后一条测试），数没有受影响 |
| 3 | 各按各的法规上限 | `regulatory.py`：通信读法读 `fcc15255.eirp_avg_dbm`，雷达读法跑 vendored 的 `link/compliance.py`；ay 每行两个版本 | `test_law3_every_row_states_its_rule_and_limit_…`、`_no_row_runs_at_another_rows_limit`、`_the_vendored_check_reproduces_fmcw_radars_own_report`（逐字的副本经 `check_emission`、限值由本库的 `fcc_number` 从 spec_sources 取，在 fmcw_radar 默认帧上逐档等于它的报告） | 守住 |
| 4 | 两条独立的路 | `budget.py`（雷达方程 + 处理增益；压缩 / ADC / 相噪三项判据）对 `wavesim.py`（vendored 的构造 → L-CEF 或 TRN 场 → 成形 → 点目标信道 → 接收机的限幅器与 ADC → 相关接收 → 距离-多普勒图，用 fmcw_radar 的读图函数读峰与底） | `test_law4_the_two_roads_agree_within_1_db_on_every_ay_row`（八行，现状 ≤ 0.21 dB）、`_the_difference_is_a_column_of_the_table`、`_the_receivers_cost_has_both_roads_where_the_closed_form_claims_to_hold`；场景（示例 04）：`tests/test_scene.py::test_a_fast_target_on_the_map_by_two_roads`、`::test_a_fast_target_adds_up_again_on_the_map_of_its_own_fold`、`::test_the_fold_maps_noise_is_as_alike_as_the_closed_form_says`、`::test_which_fold_on_the_maps_by_two_roads`、`::test_a_target_on_the_keystone_maps_by_two_roads`、`::test_the_noise_does_not_know_it_was_re_aligned`、`::test_which_fold_on_the_keystone_maps_by_two_roads`、`::test_the_fold_decision_by_two_roads`；分布目标（示例 04 §8）：`tests/test_body.py::test_law4_every_points_cell_has_the_same_level_on_both_roads`（电平：闭式对波形）、`::test_law4_the_cfar_run_on_noise_agrees_with_the_closed_form`（探测：闭式对 CA-CFAR 真跑）、`::test_the_single_frames_are_the_whole_of_it`、`::test_the_one_point_by_the_same_sums_needs_what_the_table_says`；只有一条路的（A 行、灵敏度行、起伏的点）由 `::test_section_8_says_what_has_one_road` 守着写明；多径（示例 04 §9）：`tests/test_multipath.py::test_law4_every_paths_cell_has_the_same_level_on_both_roads`、`::test_law4_the_cfar_run_on_noise_agrees_with_the_closed_form`（目标的格与像的格）、`::test_fresnel_on_the_permittivity_is_the_entrys_reflection_loss`，闭式自己站不站得住由 `::test_every_step_of_the_phase_needs_its_own_training_cells`、`::test_the_one_phase_is_stepped_evenly_not_drawn` 守着，只有一条路的（A 行、各扫描表、墙后的像）由 `::test_section_9_says_what_has_one_road` 守着写明；会动的杂波（示例 04 §10）：`tests/test_clutter.py::test_law4_every_points_cell_has_the_same_level_on_both_roads`（64 个点各自的格与平均图：闭式对波形，路径带加速度）、`::test_law4_the_cfar_run_on_noise_agrees_with_the_closed_form`（吊扇过门限的点、目标的格），仿真器的加速度项由 `::test_every_packet_of_a_changing_path_is_the_steady_paths_packet_at_that_moment`（变速路径的第 k 包 = 当时那条匀速路径的第 k 包）、`::test_a_path_with_no_acceleration_is_the_path_it_was` 守着，闭式自己站不站得住由 `::test_fewer_values_of_the_threshold_are_enough`、`::test_a_changing_rate_moves_the_point_to_its_mid_frame_row` 守着，只有一条路的（A 行、转动的代价、别的吊扇、窗帘）与没有出处的（吊扇的 RCS）由 `::test_section_10_says_what_has_no_source_and_what_has_one_road` 守着写明 | 守住。压缩判据 2026-11-25 起也有两条路（闭式：fmcw_radar 的小信号理论；仿真：接收端的限幅器），第一轮只有闭式 |
| 5 | 数值指纹 | `tools/fingerprint.py`：表的每个数、两条路的中间量、两种发射场与四种仿真帧的图，10623 个值（2026-12-19：对照表 1080 个、示例 01 的研究 2262 个、示例 02 的发射阵列 771 个、示例 03 的接收阵列 502 个、示例 04 的场景 5992 个，其余是场与仿真帧；标量 repr、数组 SHA-256）；记录 `tools/fingerprint.json` 入库并带环境（换了环境标量比到 1e-6，所以舍入残差不当读数记：低于 `Simulator.rounding_dbc` 的电平按界记，记录里 −150 dB 以下的值只许是这些界，`test_no_rounding_residue_is_kept_as_a_number`）；CI 的 fingerprint 作业并排记录 base 与 head | `tests/test_fingerprint.py` | 守住 |
| 6 | vendor 纪律 | `src/jcas60/vendor/`：22 个文件，全部 verbatim（`processing/rd.py` 自 fmcw_radar#44 起也是）；`tools/vendor_check.py --strict`；A 行的报告不是上游仓库里的文件，由 `tools/upstream_report.py` 从 pin 的提交（`git archive` 导出到临时目录）重新生成后核对 | `tests/test_vendor.py`（完整 SHA、三处写的 pin 一致、strict 通过、只拷用到的）、`test_table.py::test_the_recorded_report_is_what_the_pinned_fmcw_radar_writes`；CI 的 vendor-drift 作业把三个上游检出到 pin 上真跑 | 守住 |
| 7 | 措辞 | `jcas60.WORDING`，示例第 2 行；`bf.py` 把感知帧逐项对 spec_sources 的 802.11bf 条目（示例 §11），每项给出条目、本库的做法与“对得上 / 对不上 / 条目没有定 / 没有条目” | `test_law7_no_conformance_claim_anywhere`（全仓库没有一句一致性声称）、`_what_is_said_is_checked_item_by_item_against_the_entries`（“对得上”是由条目算出来的；放不进字段的帧、回包晚于 BRPIFS 的交换、数据域不到下限的包都会被报成“对不上”） | 守住。2026-11-25 之前的写法是“有条目之前不说”：条目到了（spec_sources#54），措辞没有放宽，多了逐项核对 |

## 里程碑 0 的边界

- **同一组数字，不是同一个对象。** 不 vendor mmw60_trx 的 `Frontend60`：它站在整条 wifitrx 链上（依赖私有的 wifi_trx_cal），fmcw_radar 0.2.8 做过同一个决定。代价：不是“同一个实例”跨库，而是本库里一个实例、数与出处同一份。
- **A 行不重算。** 表里 A 行的每个格子要么是报告里的一个值（`test_table.py::ROW_A` 逐项对），要么由报告里的数推出并标 derived（Pd 0.9 的距离、处理增益、空口占比）。
- **拷不出来的不硬拷，请上游拆。** `ay/training.py` 带进 mmw60 的垫片、它的本地表和第二份 spec_sources，没有拷（也用不上：它是 OFDM 速率的场）；单载波的训练场请 mmw60_trx 拆成了只依赖 numpy 的 `ay/preamble.py`（mmw60_trx#89）。`link/compliance.py` 原来的两行 import 指向 fmcw_radar 的配置层与来源表，第一版只改 import 行、给 `check()` 喂一个只带那几个属性的对象；fmcw_radar#42 之后它加载时不导入自己库的任何东西，取限值的函数是参数，现在逐字 vendor、调 `check_emission`。A 行“Pd 0.9 的距离”也从本库的外推改成读报告的 `detection.range_at_pd`。

## 分层

```
sources (三张表, Num, TRACE)        bf (感知帧 ↔ 802.11bf 条目, 只报告不出数)
   └─ frontend.shared() ── config.setup() ──┬─ budget   (闭式)
field.l_cef() (vendor: preamble, golay) ────┤─ wavesim  (波形级; vendor: rd, cfar)
fmcw_row (报告 JSON, 示例 00 文本) ─────────┤─ regulatory (vendor: compliance)
                                            └─ table.build() → render() → examples/00
studies (表之外的研究: 同一个 Setup, 每项只改一样, 两条路) ── build() → render() → examples/01
```

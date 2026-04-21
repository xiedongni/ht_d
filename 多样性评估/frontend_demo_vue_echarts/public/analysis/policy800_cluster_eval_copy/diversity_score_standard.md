# 策略多样性百分制评分标准

## 1. 评分目标
在 `policy800_cluster_eval` 现有产物基础上，建立 0-100 的可复现评分，用于衡量策略集合的行为多样性。

## 2. 总分公式
- 总分：`Score = 100 * (0.30*A + 0.25*B + 0.25*C + 0.20*D)`
- 子分均归一到 `[0,1]`，最终保留 1 位小数并截断到 `[0,100]`。

## 3. 子分定义与输入
- `A 行为分离度`：来自 `*_k_search_scores.csv` 的最优 `silhouette` 与 `davies_bouldin`（反向），跨算法加权融合。
- `B 覆盖与均衡度`：来自 `*_cluster_labels.csv` 的策略-簇分布，计算覆盖度与归一化熵后融合。
- `C 结果可辨性`：来自 `*_cluster_metrics.csv` 的簇间差异（success/长度/蓝方燃料/红方燃料）。
- `D 动作分布多样性`：来自 `策略数据目录/*/evaluation_steps.jsonl` 的 `action=[mag,theta,phi]` 及回合内 `action_mag` 时序变化。

## 4. 归一化与融合规则
- `A` 在方法间做 min-max（silhouette 正向、DBI 反向），单方法内 `0.7*sil + 0.3*dbi_inv`。
- `B` 单策略内 `0.5*coverage + 0.5*entropy_norm`，再对策略求均值；最后跨方法加权。
- `C` 对四类业务指标计算簇间离散度（CV 与跨度融合），再跨指标/方法求平均。
- `D` 取策略两两动作分布 JSD（强度/方向/时序）融合：`0.5*mag + 0.3*dir + 0.2*temporal`，并做经验标定。

## 5. 等级阈值
- `85-100`：高多样性
- `70-84`：较高多样性
- `55-69`：中等多样性
- `<55`：多样性不足

## 6. 本次计算结果
- 总分：`53.5` / 100
- 等级：`多样性不足`
- 分项分见 `diversity_score_breakdown.csv`，策略级子分见 `diversity_score_policy_subscores.csv`。

<script setup>
import { computed, onMounted, ref } from 'vue'
import EChart from '../components/EChart.vue'
import { fetchAnalysisCsv, fetchAnalysisJson } from '../lib/analysisData'
import { fetchCsv } from '../lib/policy800Data'
import { useMethodStore } from '../state/methodStore'
import './_ui.css'

const { method, methods, setMethod } = useMethodStore()

const loading = ref(false)
const err = ref('')
const diversity = ref(null)
const quantitativeRows = ref([])

async function load() {
  loading.value = true
  err.value = ''
  try {
    diversity.value = await fetchAnalysisJson('diversity_score_breakdown.json')
    quantitativeRows.value = await fetchCsv('quantitative_policy_table.csv')
  } catch (e) {
    err.value = e?.message || String(e)
  } finally {
    loading.value = false
  }
}

onMounted(load)

const score = computed(() => {
  const d = diversity.value || {}
  const s =
    d.total_score_0_100 ??
    d.total_score ??
    d.total ??
    d.score ??
    d.diversity_score ??
    (typeof d === 'number' ? d : null)
  return typeof s === 'number' ? s : null
})

const level = computed(() => {
  const d = diversity.value || {}
  if (typeof d.level === 'string' && d.level) return d.level
  if (score.value == null) return '—'
  if (score.value >= 80) return '高'
  if (score.value >= 60) return '中'
  return '低'
})

const breakdownPairs = computed(() => {
  const d = diversity.value || {}
  const dimScores = d.dimension_scores_0_100
  if (dimScores && typeof dimScores === 'object') {
    const labelMap = {
      A_behavior_separation: 'A 行为分离度',
      B_coverage_balance: 'B 覆盖与均衡度',
      C_efficiency_discriminability: 'C 结果可辨性',
      D_action_distribution_diversity: 'D 动作分布多样性',
    }
    return Object.entries(dimScores)
      .map(([k, v]) => ({
        key: k,
        name: labelMap[k] || k,
        value: typeof v === 'number' ? v : Number(v),
      }))
      .filter((x) => Number.isFinite(x.value))
  }
  return []
})

const dimensionRows = computed(() => {
  const d = diversity.value || {}
  const dimScores = d.dimension_scores_0_100 || {}
  const dimWeights = d.dimension_weights || {}
  const defs = [
    { key: 'A_behavior_separation', name: 'A 行为分离度' },
    { key: 'B_coverage_balance', name: 'B 覆盖与均衡度' },
    { key: 'C_efficiency_discriminability', name: 'C 结果可辨性' },
    { key: 'D_action_distribution_diversity', name: 'D 动作分布多样性' },
  ]
  return defs
    .map((x) => {
      const s = Number(dimScores[x.key])
      const w = Number(dimWeights[x.key])
      if (!Number.isFinite(s) || !Number.isFinite(w)) return null
      return {
        维度: x.name,
        维度得分: s.toFixed(2),
        权重占比: `${(w * 100).toFixed(0)}%`,
        加权贡献分: (s * w).toFixed(2),
      }
    })
    .filter(Boolean)
})

const totalContribution = computed(() =>
  dimensionRows.value.reduce((acc, r) => acc + Number(r.加权贡献分), 0).toFixed(2)
)

const pieOption = computed(() => {
  const pairs = breakdownPairs.value
  if (!pairs.length) return null
  return {
    title: { text: '多样性评分明细（四维）', left: 'center' },
    tooltip: {
      trigger: 'item',
      formatter: (p) => `${p.name}<br/>${p.value.toFixed(2)}（${p.percent.toFixed(1)}%）`,
    },
    legend: { orient: 'vertical', right: 10, top: 'middle' },
    series: [
      {
        type: 'pie',
        radius: ['35%', '65%'],
        center: ['40%', '50%'],
        data: pairs.map((x) => ({ name: x.name, value: x.value })),
        label: {
          formatter: (p) => `${p.name}\n${Number(p.value).toFixed(2)}分 (${p.percent.toFixed(1)}%)`,
        },
      },
    ],
  }
})

const tableRows = computed(() =>
  (quantitativeRows.value || []).map((r) => ({
    策略: r.policy,
    实验次数: r.n_episodes,
    胜率: typeof r.success_rate === 'number' ? r.success_rate.toFixed(4) : r.success_rate,
    平均步长: typeof r.mean_episode_length === 'number' ? r.mean_episode_length.toFixed(4) : r.mean_episode_length,
    蓝方燃料平均消耗: typeof r.mean_blue_fuel_used === 'number' ? r.mean_blue_fuel_used.toFixed(4) : r.mean_blue_fuel_used,
    红方燃料平均消耗: typeof r.mean_red_fuel_used === 'number' ? r.mean_red_fuel_used.toFixed(4) : r.mean_red_fuel_used,
  }))
)

const clusterFigureMap = {
  kmeans: {
    label: 'KMeans',
    file: 'kmeans_policy_cluster_mix.png',
  },
  gmm: {
    label: 'GMM',
    file: 'gmm_policy_cluster_mix.png',
  },
  agglomerative: {
    label: 'Agglomerative',
    file: 'agglomerative_policy_cluster_mix.png',
  },
  spectral: {
    label: 'Spectral',
    file: 'spectral_policy_cluster_mix.png',
  },
}

const currentClusterFigure = computed(() => clusterFigureMap[method.value] || clusterFigureMap.kmeans)
</script>

<template>
  <div>
    <div class="pageHeader">
      <div>
        <div class="pageTitle">策略多样性总览</div>
        <div class="pageSub">基础指标、四维评分、聚类结果一页展示</div>
      </div>
      <div class="controls">
        <label class="ctrl">
          <span>method</span>
          <select :value="method" @change="(e) => setMethod(e.target.value)">
            <option v-for="m in methods" :key="m" :value="m">{{ m }}</option>
          </select>
        </label>
        <button class="btn" :disabled="loading" @click="load">重新加载</button>
      </div>
    </div>

    <div v-if="err" class="error"><b>加载失败</b>：{{ err }}</div>

    <section class="grid2">
      <div class="card">
        <div class="cardTitle">多样性总分</div>
        <div style="font-size: 44px; font-weight: 900; line-height: 1; margin-top: 10px">
          {{ score == null ? '—' : score.toFixed(1) }}
        </div>
        <div class="muted" style="margin-top: 8px">等级：{{ level }}</div>
        <div class="muted" style="margin-top: 8px">当前算法：<code>{{ method }}</code></div>
      </div>

      <div class="card">
        <div class="cardTitle">基础指标（不同策略）</div>
        <div class="tableWrap">
          <table v-if="tableRows.length">
            <thead>
              <tr>
                <th v-for="k in Object.keys(tableRows[0])" :key="k">{{ k }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(r, i) in tableRows" :key="i">
                <td v-for="k in Object.keys(tableRows[0])" :key="k">{{ r[k] }}</td>
              </tr>
            </tbody>
          </table>
          <div v-else class="muted">—</div>
        </div>
      </div>

      <div class="card span2">
        <div class="cardTitle">多样性评分明细（饼状图）</div>
        <EChart v-if="pieOption" :option="pieOption" :height="420" />
        <div v-else class="muted">当前 breakdown 结构不满足饼图解析。</div>
        <div class="muted" style="margin-top: 10px">
          维度说明：A=行为分离度；B=覆盖与均衡度；C=结果可辨性；D=动作分布多样性
        </div>
        <div class="tableWrap" style="margin-top: 8px">
          <table v-if="dimensionRows.length">
            <thead>
              <tr>
                <th v-for="k in Object.keys(dimensionRows[0])" :key="k">{{ k }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(r, i) in dimensionRows" :key="i">
                <td v-for="k in Object.keys(dimensionRows[0])" :key="k">{{ r[k] }}</td>
              </tr>
              <tr>
                <td><b>总计</b></td>
                <td>-</td>
                <td>-</td>
                <td><b>{{ totalContribution }}</b></td>
              </tr>
            </tbody>
          </table>
          <div v-else class="muted">暂无维度分解数据。</div>
        </div>
        <div class="muted" style="margin-top: 8px">
          最终总分 = 各维度加权贡献分之和（当前：{{ totalContribution }}，页面显示总分：{{ score == null ? '—' : score.toFixed(1) }}）。
        </div>
      </div>

      <div class="card span2">
        <div class="cardTitle">当前数据聚类情况</div>
        <div class="muted" style="margin-bottom:8px">
          当前展示算法：<code>{{ currentClusterFigure.label }}</code>
        </div>
        <div>
          <img
            :src="`/analysis/policy800_cluster_eval_copy/figures/${currentClusterFigure.file}`"
            style="width:100%;border:1px solid #eee;border-radius:10px"
          />
        </div>
      </div>
    </section>
  </div>
</template>


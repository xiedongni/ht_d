<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import EChart from '../components/EChart.vue'
import { fetchAnalysisCsv } from '../lib/analysisData'
import { useMethodStore } from '../state/methodStore'
import './_ui.css'

const { method, methods, setMethod } = useMethodStore()

const loading = ref(false)
const err = ref('')
const kSearch = ref([])
const metrics = ref([])
const stability = ref([])

function fileFor(kind) {
  const m = method.value
  if (kind === 'k') return `${m}_k_search_scores.csv`
  if (kind === 'metrics') return `${m}_cluster_metrics.csv`
  if (kind === 'stab') return `${m}_stability.csv`
  return ''
}

async function load() {
  loading.value = true
  err.value = ''
  try {
    kSearch.value = await fetchAnalysisCsv(fileFor('k'))
    metrics.value = await fetchAnalysisCsv(fileFor('metrics'))
    stability.value = await fetchAnalysisCsv(fileFor('stab'))
  } catch (e) {
    err.value = e?.message || String(e)
  } finally {
    loading.value = false
  }
}

watch(method, load)
onMounted(load)

function firstKey(row, keys) {
  if (!row) return null
  const ks = Object.keys(row)
  return keys.find((k) => ks.includes(k)) || null
}

const kOption = computed(() => {
  const rows = kSearch.value || []
  const r0 = rows[0]
  if (!r0) return null
  const kKey = firstKey(r0, ['k', 'n_clusters', 'clusters'])
  const silKey = firstKey(r0, ['silhouette', 'silhouette_score', 'score'])
  if (!kKey || !silKey) return null
  const xs = rows.map((r) => r[kKey])
  const ys = rows.map((r) => r[silKey])
  return {
    title: { text: `K 搜索（${method.value}）`, left: 'center' },
    tooltip: { trigger: 'axis' },
    grid: { top: 60, left: 60, right: 20, bottom: 50 },
    xAxis: { type: 'category', data: xs, name: 'k' },
    yAxis: { type: 'value', name: silKey },
    series: [{ type: 'line', data: ys, smooth: true }],
  }
})

const stabilityOption = computed(() => {
  const rows = stability.value || []
  const r0 = rows[0]
  if (!r0) return null
  const xKey = firstKey(r0, ['k', 'n_clusters', 'clusters', 'round', 'iteration'])
  const ariKey = firstKey(r0, ['ari', 'ARI', 'mean_ari'])
  const nmiKey = firstKey(r0, ['nmi', 'NMI', 'mean_nmi'])
  if (!xKey || (!ariKey && !nmiKey)) return null
  const xs = rows.map((r) => r[xKey])
  const series = []
  if (ariKey) series.push({ name: 'ARI', type: 'line', data: rows.map((r) => r[ariKey]), smooth: true })
  if (nmiKey) series.push({ name: 'NMI', type: 'line', data: rows.map((r) => r[nmiKey]), smooth: true })
  return {
    title: { text: `稳定性（${method.value}）`, left: 'center' },
    tooltip: { trigger: 'axis' },
    legend: { top: 30 },
    grid: { top: 70, left: 60, right: 20, bottom: 50 },
    xAxis: { type: 'category', data: xs, name: xKey },
    yAxis: { type: 'value' },
    series,
  }
})
</script>

<template>
  <div>
    <div class="pageHeader">
      <div>
        <div class="pageTitle">聚类结构</div>
        <div class="pageSub">展示当前算法下的 K 搜索、稳定性与关键聚类图</div>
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
      <div class="card span2">
        <div class="cardTitle">K 搜索曲线</div>
        <EChart v-if="kOption" :option="kOption" :height="360" />
        <div v-else class="muted">暂无可用数据。</div>
      </div>

      <div class="card span2">
        <div class="cardTitle">稳定性曲线（ARI/NMI）</div>
        <EChart v-if="stabilityOption" :option="stabilityOption" :height="360" />
        <div v-else class="muted">暂无可用数据。</div>
      </div>

      <div class="card span2">
        <div class="cardTitle">聚类指标表（前 50 行）</div>
        <div class="tableWrap">
          <table v-if="metrics.length">
            <thead>
              <tr>
                <th v-for="k in Object.keys(metrics[0])" :key="k">{{ k }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(r, i) in metrics.slice(0, 50)" :key="i">
                <td v-for="k in Object.keys(metrics[0])" :key="k">{{ r[k] }}</td>
              </tr>
            </tbody>
          </table>
          <div v-else class="muted">—</div>
        </div>
      </div>

      <div class="card span2">
        <div class="cardTitle">关键图（来自 analysis/figures）</div>
        <div class="muted" style="margin-bottom: 8px">
          这些图是离线脚本生成的 PNG，适合直接用于汇报；前端也可以用它们快速落地静态展示。
        </div>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px">
          <div>
            <div class="muted" style="margin-bottom: 6px">四算法 K 搜索</div>
            <img
              :src="`/analysis/policy800_cluster_eval_copy/figures/四算法_k搜索轮廓系数.png`"
              style="width: 100%; border: 1px solid #eee; border-radius: 10px"
            />
          </div>
          <div>
            <div class="muted" style="margin-bottom: 6px">policy-cluster mix（{{ method }}）</div>
            <img
              :src="`/analysis/policy800_cluster_eval_copy/figures/${method}_policy_cluster_mix.png`"
              style="width: 100%; border: 1px solid #eee; border-radius: 10px"
            />
          </div>
          <div>
            <div class="muted" style="margin-bottom: 6px">红方响应：按簇箱线图</div>
            <img
              :src="`/analysis/policy800_cluster_eval_copy/figures/red_response_by_cluster_boxplots.png`"
              style="width: 100%; border: 1px solid #eee; border-radius: 10px"
            />
          </div>
          <div>
            <div class="muted" style="margin-bottom: 6px">红方响应：策略×簇热图</div>
            <img
              :src="`/analysis/policy800_cluster_eval_copy/figures/red_response_policy_cluster_heatmap.png`"
              style="width: 100%; border: 1px solid #eee; border-radius: 10px"
            />
          </div>
        </div>
      </div>
    </section>
  </div>
</template>


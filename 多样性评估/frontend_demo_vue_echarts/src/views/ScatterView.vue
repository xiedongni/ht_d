<script setup>
import { computed, onMounted, ref } from 'vue'
import EChart from '../components/EChart.vue'
import { asNumber, fetchCsv } from '../lib/policy800Data'
import { useMethodStore } from '../state/methodStore'
import './_ui.css'

const { method, methods, setMethod } = useMethodStore()

const loading = ref(false)
const err = ref('')
const rows = ref([])

const colorBy = ref('cluster') // cluster|policy|success
const policyFilter = ref('ALL')
const successFilter = ref('ALL') // ALL|1|0

async function load() {
  loading.value = true
  err.value = ''
  try {
    rows.value = await fetchCsv('scatter_episodes.csv')
  } catch (e) {
    err.value = e?.message || String(e)
  } finally {
    loading.value = false
  }
}
onMounted(load)

const policies = computed(() => {
  const set = new Set((rows.value || []).map((r) => r.policy).filter(Boolean))
  return Array.from(set).sort()
})

const clusterKey = computed(() => `${method.value}_cluster`)

const filteredRows = computed(() => {
  let xs = rows.value || []
  if (policyFilter.value !== 'ALL') xs = xs.filter((r) => r.policy === policyFilter.value)
  if (successFilter.value !== 'ALL') xs = xs.filter((r) => String(r.success) === successFilter.value)
  return xs
})

const option = computed(() => {
  const xs = filteredRows.value
  if (!xs.length) return null

  // prefer showing fuel_used tradeoff as the 2D plane (present in current csv)
  const xKey = 'blue_fuel_used'
  const yKey = 'red_fuel_used'

  const legendKey = colorBy.value === 'cluster' ? clusterKey.value : colorBy.value
  const groups = new Map()
  for (const r of xs) {
    const x = asNumber(r[xKey])
    const y = asNumber(r[yKey])
    if (x == null || y == null) continue
    const g =
      legendKey === 'policy'
        ? r.policy
        : legendKey === 'success'
          ? String(r.success)
          : String(r[legendKey])
    if (!groups.has(g)) groups.set(g, [])
    groups.get(g).push([x, y, r])
  }

  const series = Array.from(groups.entries()).map(([name, data]) => ({
    name,
    type: 'scatter',
    symbolSize: 6,
    data,
  }))

  return {
    title: { text: `回合散点（${xKey} vs ${yKey}）`, left: 'center' },
    tooltip: {
      trigger: 'item',
      formatter: (p) => {
        const r = p.data?.[2] || {}
        return [
          `policy: ${r.policy ?? ''}`,
          `episode: ${r.episode ?? ''}`,
          `success: ${r.success ?? ''}`,
          `len: ${r.episode_length_result ?? ''}`,
          `${clusterKey.value}: ${r[clusterKey.value] ?? ''}`,
          `${xKey}: ${p.data?.[0]}`,
          `${yKey}: ${p.data?.[1]}`,
        ].join('<br/>')
      },
    },
    legend: { top: 32, type: 'scroll' },
    grid: { top: 80, left: 70, right: 30, bottom: 60 },
    xAxis: { type: 'value', name: xKey },
    yAxis: { type: 'value', name: yKey },
    series,
  }
})
</script>

<template>
  <div>
    <div class="pageHeader">
      <div>
        <div class="pageTitle">散点图</div>
        <div class="pageSub">加载：<code>/policy800/scatter_episodes.csv</code>（包含四算法簇标签，可联动 method）</div>
      </div>
      <div class="controls">
        <label class="ctrl">
          <span>method</span>
          <select :value="method" @change="(e) => setMethod(e.target.value)">
            <option v-for="m in methods" :key="m" :value="m">{{ m }}</option>
          </select>
        </label>
        <label class="ctrl">
          <span>colorBy</span>
          <select v-model="colorBy">
            <option value="cluster">cluster（按 {{ clusterKey }}）</option>
            <option value="policy">policy</option>
            <option value="success">success</option>
          </select>
        </label>
        <label class="ctrl">
          <span>policy</span>
          <select v-model="policyFilter">
            <option value="ALL">ALL</option>
            <option v-for="p in policies" :key="p" :value="p">{{ p }}</option>
          </select>
        </label>
        <label class="ctrl">
          <span>success</span>
          <select v-model="successFilter">
            <option value="ALL">ALL</option>
            <option value="1">1</option>
            <option value="0">0</option>
          </select>
        </label>
        <button class="btn" :disabled="loading" @click="load">重新加载</button>
      </div>
    </div>

    <div v-if="err" class="error"><b>加载失败</b>：{{ err }}</div>

    <div class="card">
      <div class="cardTitle">Episodes scatter</div>
      <div class="muted" style="margin-bottom: 8px">
        当前联动簇列：<code>{{ clusterKey }}</code>；点位平面：<code>blue_fuel_used</code> vs <code>red_fuel_used</code>。
      </div>
      <EChart v-if="option" :option="option" :height="560" />
      <div v-else class="muted">—</div>
    </div>
  </div>
</template>


<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import EChart from '../components/EChart.vue'
import { asNumber, fetchJson } from '../lib/policy800Data'
import { useMethodStore } from '../state/methodStore'
import './_ui.css'

const { method, methods, setMethod } = useMethodStore()
const loading = ref(false)
const err = ref('')
const heatmap = ref(null)

async function load() {
  loading.value = true
  err.value = ''
  try {
    heatmap.value = await fetchJson(`heatmap_${method.value}.json`)
  } catch (e) {
    err.value = e?.message || String(e)
  } finally {
    loading.value = false
  }
}

watch(method, load)
onMounted(load)

const option = computed(() => {
  const h = heatmap.value
  const xLabels = h?.x_labels || []
  const yLabels = h?.y_labels || []
  const values = h?.values || []
  const data = []
  for (let yi = 0; yi < values.length; yi++) {
    const row = values[yi] || []
    for (let xi = 0; xi < row.length; xi++) {
      const v = asNumber(row[xi])
      if (v == null) continue
      data.push([xi, yi, v])
    }
  }
  return {
    title: { text: `Heatmap (${method.value})`, left: 'center' },
    tooltip: {
      position: 'top',
      formatter: (p) => {
        const xi = p.data?.[0]
        const yi = p.data?.[1]
        const v = p.data?.[2]
        return `${yLabels[yi] || yi} × ${xLabels[xi] || xi}<br/>value: ${v}`
      },
    },
    grid: { top: 60, left: 120, right: 40, bottom: 90 },
    xAxis: { type: 'category', data: xLabels, axisLabel: { rotate: 30 } },
    yAxis: { type: 'category', data: yLabels },
    visualMap: { min: 0, max: 1, calculable: true, orient: 'vertical', left: 'right', top: 'center' },
    series: [{ name: 'heatmap', type: 'heatmap', data }],
  }
})
</script>

<template>
  <div>
    <div class="pageHeader">
      <div>
        <div class="pageTitle">聚类热力图</div>
        <div class="pageSub">加载：<code>/policy800/heatmap_{{ method }}.json</code></div>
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

    <div class="card">
      <div class="cardTitle">Heatmap</div>
      <EChart v-if="heatmap" :option="option" :height="520" />
      <div v-else class="muted">—</div>
    </div>
  </div>
</template>


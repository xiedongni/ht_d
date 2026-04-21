<script setup>
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import * as echarts from 'echarts'

const props = defineProps({
  option: { type: Object, required: true },
  height: { type: Number, default: 420 },
})

const el = ref(null)
let chart = null

function ensure() {
  if (!el.value) return null
  if (!chart) chart = echarts.init(el.value)
  return chart
}

function render() {
  const c = ensure()
  if (!c) return
  c.setOption(props.option, { notMerge: true, lazyUpdate: true })
}

onMounted(() => {
  render()
  window.addEventListener('resize', resize)
})

function resize() {
  chart?.resize()
}

watch(
  () => props.option,
  () => render(),
  { deep: true }
)

onBeforeUnmount(() => {
  window.removeEventListener('resize', resize)
  chart?.dispose()
  chart = null
})
</script>

<template>
  <div ref="el" class="chart" :style="{ height: `${height}px` }"></div>
</template>

<style scoped>
.chart {
  width: 100%;
}
</style>


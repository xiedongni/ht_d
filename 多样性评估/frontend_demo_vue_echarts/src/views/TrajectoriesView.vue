<script setup>
import { computed, onMounted, ref, watch } from 'vue'
import EChart from '../components/EChart.vue'
import { fetchJson } from '../lib/policy800Data'
import './_ui.css'

const loading = ref(false)
const err = ref('')
const idx = ref(null)
const selected = ref(null)
const traj = ref(null)
const metric = ref('fuel')

async function load() {
  loading.value = true
  err.value = ''
  try {
    idx.value = await fetchJson('trajectories_index.json')
  } catch (e) {
    err.value = e?.message || String(e)
  } finally {
    loading.value = false
  }
}
onMounted(load)

const items = computed(() => idx.value?.items || idx.value?.trajectories || [])
const basePath = computed(() => idx.value?.base_path || 'trajectories')

function normalizeItem(it) {
  if (typeof it === 'string') return { path: it }
  return { ...it, path: it.path || it.file || it.filename }
}

const grouped = computed(() => {
  const map = new Map()
  for (const raw of items.value || []) {
    const it = normalizeItem(raw)
    const policy = it.policy || String(it.path || '').split('_ep')[0] || 'unknown'
    if (!map.has(policy)) map.set(policy, [])
    map.get(policy).push(it)
  }
  return Array.from(map.entries()).map(([policy, arr]) => ({
    policy,
    items: arr.slice().sort((a, b) => String(a.path).localeCompare(String(b.path))),
  }))
})

async function loadTrajectory(path) {
  err.value = ''
  try {
    traj.value = await fetchJson(`${basePath.value}/${path}`)
  } catch (e) {
    err.value = e?.message || String(e)
    traj.value = null
  }
}

watch(
  () => selected.value,
  async (v) => {
    if (!v?.path) return
    await loadTrajectory(v.path)
  }
)

const seriesRows = computed(() => traj.value?.series || [])

const chartOption = computed(() => {
  const rows = seriesRows.value
  if (!rows.length) return null
  const xs = rows.map((r) => r.step ?? r.t ?? r.time ?? r.sim_time)

  const get = (k) => rows.map((r) => (typeof r[k] === 'boolean' ? (r[k] ? 1 : 0) : r[k]))

  const series = []
  if (metric.value === 'fuel') {
    series.push({ name: 'blue_fuel_remaining', type: 'line', data: get('blue_fuel_remaining'), smooth: true })
    series.push({ name: 'red_fuel_remaining', type: 'line', data: get('red_fuel_remaining'), smooth: true })
  } else if (metric.value === 'action') {
    series.push({ name: 'action_mag', type: 'line', data: get('action_mag'), smooth: true })
    series.push({ name: 'action_theta', type: 'line', data: get('action_theta'), smooth: true })
    series.push({ name: 'action_phi', type: 'line', data: get('action_phi'), smooth: true })
  } else if (metric.value === 'speed') {
    series.push({ name: 'rel_speed', type: 'line', data: get('rel_speed'), smooth: true })
  } else if (metric.value === 'visibility') {
    series.push({ name: 'visibility(0/1)', type: 'line', data: get('visibility'), step: 'middle' })
  }

  return {
    title: { text: '轨迹时间序列', left: 'center' },
    tooltip: { trigger: 'axis' },
    legend: { top: 30, type: 'scroll' },
    grid: { top: 70, left: 60, right: 20, bottom: 50 },
    xAxis: { type: 'category', data: xs, name: 'step' },
    yAxis: { type: 'value' },
    series,
  }
})
</script>

<template>
  <div>
    <div class="pageHeader">
      <div>
        <div class="pageTitle">轨迹索引</div>
        <div class="pageSub">选择轨迹后查看动作、燃料与速度时间序列</div>
      </div>
      <div class="controls">
        <button class="btn" :disabled="loading" @click="load">重新加载</button>
      </div>
    </div>

    <div v-if="err" class="error"><b>加载失败</b>：{{ err }}</div>

    <section style="display: grid; grid-template-columns: 360px 1fr; gap: 12px">
      <div class="card" style="max-height: calc(100svh - 160px); overflow: auto">
        <div class="cardTitle">轨迹列表（按策略分组）</div>
        <div v-if="!items.length" class="muted">—</div>
        <div v-else>
          <details v-for="g in grouped" :key="g.policy" open style="margin-bottom: 10px">
            <summary style="cursor: pointer; font-weight: 700; font-size: 12px">
              {{ g.policy }}（{{ g.items.length }}）
            </summary>
            <ul style="margin: 6px 0 0; padding-left: 18px; font-size: 12px; line-height: 1.6">
              <li v-for="it in g.items" :key="it.path">
                <a
                  href="#"
                  @click.prevent="selected = it"
                  :style="{ color: selected?.path === it.path ? '#1d4ed8' : '#111' }"
                >
                  {{ it.path }}
                </a>
              </li>
            </ul>
          </details>
        </div>
      </div>

      <div class="card">
        <div class="cardTitle">轨迹详情</div>
        <div class="muted" v-if="!selected">请先在左侧选择一条轨迹。</div>
        <div v-else style="margin-bottom: 10px">
          <div class="muted">
            当前：<code>{{ selected.path }}</code>
            <span v-if="traj?.same_initial_condition_group">同组：{{ traj.same_initial_condition_group }}</span>
          </div>
          <div class="controls" style="margin-top: 8px; justify-content: flex-start">
            <label class="ctrl">
              <span>metric</span>
              <select v-model="metric">
                <option value="fuel">fuel</option>
                <option value="speed">rel_speed</option>
                <option value="action">action</option>
                <option value="visibility">visibility</option>
              </select>
            </label>
          </div>
        </div>

        <EChart v-if="chartOption" :option="chartOption" :height="520" />
        <div v-else class="muted">—</div>
      </div>
    </section>
  </div>
</template>


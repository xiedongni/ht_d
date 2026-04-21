<script setup>
import { computed, onMounted, ref } from 'vue'
import { fetchCsv, fetchJson } from '../lib/policy800Data'
import './_ui.css'

const loading = ref(false)
const err = ref('')
const quantitativeTests = ref(null)
const policyTable = ref([])

const columns = [
  { key: 'policy', label: '策略' },
  { key: 'n_episodes', label: '实验数' },
  { key: 'success_rate', label: '胜率' },
  { key: 'mean_episode_length', label: '平均步长' },
  { key: 'mean_blue_fuel_used', label: '蓝方燃料' },
  { key: 'mean_red_fuel_used', label: '红方燃料' },
]

const displayRows = computed(() => {
  return (policyTable.value || []).map((r) => ({
    policy: r.policy,
    n_episodes: r.n_episodes,
    success_rate: typeof r.success_rate === 'number' ? r.success_rate.toFixed(4) : r.success_rate,
    mean_episode_length:
      typeof r.mean_episode_length === 'number' ? r.mean_episode_length.toFixed(4) : r.mean_episode_length,
    mean_blue_fuel_used:
      typeof r.mean_blue_fuel_used === 'number' ? r.mean_blue_fuel_used.toFixed(4) : r.mean_blue_fuel_used,
    mean_red_fuel_used:
      typeof r.mean_red_fuel_used === 'number' ? r.mean_red_fuel_used.toFixed(4) : r.mean_red_fuel_used,
  }))
})

async function load() {
  loading.value = true
  err.value = ''
  try {
    quantitativeTests.value = await fetchJson('quantitative_tests.json')
    policyTable.value = await fetchCsv('quantitative_policy_table.csv')
  } catch (e) {
    err.value = e?.message || String(e)
  } finally {
    loading.value = false
  }
}

onMounted(load)
</script>

<template>
  <div>
    <div class="pageHeader">
      <div>
        <div class="pageTitle">定量总览</div>
        <div class="pageSub">加载：<code>/policy800/quantitative_tests.json</code> 与 <code>quantitative_policy_table.csv</code></div>
      </div>
      <div class="controls">
        <button class="btn" :disabled="loading" @click="load">重新加载</button>
      </div>
    </div>

    <div v-if="err" class="error"><b>加载失败</b>：{{ err }}</div>

    <section class="grid2">
      <div class="card">
        <div class="cardTitle">定量检验（JSON）</div>
        <pre class="pre">{{ quantitativeTests ? JSON.stringify(quantitativeTests, null, 2) : '—' }}</pre>
      </div>

      <div class="card">
        <div class="cardTitle">策略汇总（仅保留 5 项核心指标）</div>
        <div class="tableWrap">
          <table v-if="displayRows.length">
            <thead>
              <tr>
                <th v-for="c in columns" :key="c.key">{{ c.label }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(r, i) in displayRows.slice(0, 30)" :key="i">
                <td v-for="c in columns" :key="c.key">{{ r[c.key] }}</td>
              </tr>
            </tbody>
          </table>
          <div v-else class="muted">—</div>
        </div>
      </div>
    </section>
  </div>
</template>


<script setup>
import { computed } from 'vue'
import { ANALYSIS_BASE } from '../lib/analysisData'
import { POLICY800_BASE } from '../lib/policy800Data'
import './_ui.css'

const policyFiles = [
  'quantitative_tests.json',
  'quantitative_policy_table.csv',
  'heatmap_kmeans.json',
  'heatmap_gmm.json',
  'heatmap_agglomerative.json',
  'heatmap_spectral.json',
  'scatter_episodes.csv',
  'scatter_policy_centroids.json',
  'quadrant_policies.json',
  'quadrant_success_vs_length.json',
  'trajectories_index.json',
]

const analysisFiles = [
  'diversity_score_breakdown.json',
  'policy_summary_metrics.csv',
  'kmeans_cluster_metrics.csv',
  'gmm_cluster_metrics.csv',
  'agglomerative_cluster_metrics.csv',
  'spectral_cluster_metrics.csv',
  'kmeans_k_search_scores.csv',
  'gmm_k_search_scores.csv',
  'agglomerative_k_search_scores.csv',
  'spectral_k_search_scores.csv',
  'kmeans_stability.csv',
  'gmm_stability.csv',
  'agglomerative_stability.csv',
  'spectral_stability.csv',
  'red_response_stats.csv',
  '策略800_聚类与评估报告_自动生成摘要.md',
  '策略800_聚类技术附录.md',
  '字段字典与清洗规则.md',
]

const figureFiles = [
  'figures/diversity_score_components.png',
  'figures/diversity_score_waterfall.png',
  'figures/四算法_k搜索轮廓系数.png',
  'figures/kmeans_policy_cluster_mix.png',
  'figures/gmm_policy_cluster_mix.png',
  'figures/agglomerative_policy_cluster_mix.png',
  'figures/spectral_policy_cluster_mix.png',
  'figures/red_response_by_cluster_boxplots.png',
  'figures/red_response_policy_cluster_heatmap.png',
]

const policyLinks = computed(() => policyFiles.map((f) => ({ name: f, href: `${POLICY800_BASE}/${f}` })))
const analysisLinks = computed(() => analysisFiles.map((f) => ({ name: f, href: `${ANALYSIS_BASE}/${f}` })))
const figureLinks = computed(() => figureFiles.map((f) => ({ name: f, href: `${ANALYSIS_BASE}/${f}` })))
</script>

<template>
  <div>
    <div class="pageHeader">
      <div>
        <div class="pageTitle">下载与报告</div>
        <div class="pageSub">把当前 demo 使用的 JSON/CSV/PNG/MD 直接下载，方便前端联调与归档。</div>
      </div>
    </div>

    <section class="grid2">
      <div class="card">
        <div class="cardTitle">前端包（/policy800）</div>
        <ul style="margin: 0; padding-left: 18px; font-size: 12px; line-height: 1.7">
          <li v-for="x in policyLinks" :key="x.href">
            <a :href="x.href" target="_blank" rel="noreferrer">{{ x.name }}</a>
          </li>
        </ul>
      </div>

      <div class="card">
        <div class="cardTitle">分析产物（/analysis/policy800_cluster_eval_copy）</div>
        <ul style="margin: 0; padding-left: 18px; font-size: 12px; line-height: 1.7">
          <li v-for="x in analysisLinks" :key="x.href">
            <a :href="x.href" target="_blank" rel="noreferrer">{{ x.name }}</a>
          </li>
        </ul>
      </div>

      <div class="card span2">
        <div class="cardTitle">关键图片（PNG）</div>
        <ul style="margin: 0; padding-left: 18px; font-size: 12px; line-height: 1.7">
          <li v-for="x in figureLinks" :key="x.href">
            <a :href="x.href" target="_blank" rel="noreferrer">{{ x.name }}</a>
          </li>
        </ul>
        <div class="muted" style="margin-top: 10px">
          提示：这些 PNG 来自 `policy800_cluster_eval_copy/figures/`，可直接用在汇报页或报告页。
        </div>
      </div>
    </section>
  </div>
</template>


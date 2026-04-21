import { createRouter, createWebHistory } from 'vue-router'
import OverviewView from '../views/OverviewView.vue'
import ClusterStructureView from '../views/ClusterStructureView.vue'
import TrajectoriesView from '../views/TrajectoriesView.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/overview' },
    { path: '/overview', component: OverviewView },
    { path: '/cluster', component: ClusterStructureView },
    { path: '/trajectories', component: TrajectoriesView },
  ],
})

export default router


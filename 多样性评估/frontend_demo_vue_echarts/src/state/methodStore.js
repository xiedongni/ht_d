import { computed, ref } from 'vue'

const method = ref('kmeans')
const methods = ['kmeans', 'gmm', 'agglomerative', 'spectral']

export function useMethodStore() {
  return {
    method,
    methods,
    setMethod: (m) => {
      if (methods.includes(m)) method.value = m
    },
    label: computed(() => method.value),
  }
}


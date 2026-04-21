<template>
  <div class="layout">
    <aside class="nav">
      <div class="brand">
        <div class="brandTitle">策略多样性评估</div>
        <div class="brandSub">Policy800 Dashboard</div>
      </div>
      <nav class="navLinks">
        <RouterLink to="/overview" class="navLink">总览</RouterLink>
        <RouterLink to="/cluster" class="navLink">聚类结构</RouterLink>
        <RouterLink to="/trajectories" class="navLink">轨迹索引</RouterLink>
      </nav>
    </aside>
    <main class="main">
      <RouterView />
    </main>
  </div>
</template>

<style scoped>
.layout {
  display: grid;
  grid-template-columns: 252px 1fr;
  min-height: 100svh;
  background: #f7f8fc;
}
.nav {
  border-right: 1px solid #eceef5;
  padding: 16px 12px;
  position: sticky;
  top: 0;
  height: 100svh;
  box-sizing: border-box;
  background: #ffffff;
}
.brandTitle {
  font-weight: 900;
  font-size: 19px;
  letter-spacing: 0.3px;
}
.brandSub {
  font-size: 12px;
  color: #6c7385;
  margin-top: 4px;
}
.navLinks {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin-top: 16px;
}
.navLink {
  padding: 10px 12px;
  border-radius: 10px;
  text-decoration: none;
  color: #20263a;
  border: 1px solid transparent;
  font-weight: 600;
}
.navLink.router-link-active {
  background: linear-gradient(180deg, #f2f6ff 0%, #ebf0ff 100%);
  border-color: #d7e1ff;
  color: #1a3ea8;
}
.main {
  padding: 20px;
  max-width: 1400px;
  width: 100%;
}
@media (max-width: 1024px) {
  .layout {
    grid-template-columns: 1fr;
  }
  .nav {
    position: static;
    height: auto;
    border-right: none;
    border-bottom: 1px solid #eceef5;
  }
  .navLinks {
    flex-direction: row;
    flex-wrap: wrap;
  }
}
</style>

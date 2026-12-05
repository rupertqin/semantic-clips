import { defineConfig } from 'astro/config';
import node from '@astrojs/node';

// 本地工具：只监听回环地址，无鉴权（见 README「Web 后台」）。
// 数据不经过任何 Python HTTP 服务：Astro 的 server 端用 node:sqlite 直连同一个库。
export default defineConfig({
  output: 'server',
  adapter: node({ mode: 'standalone' }),
  server: { host: process.env.HOST || '127.0.0.1', port: Number(process.env.PORT) || 4321 },
  devToolbar: { enabled: false },
  vite: {
    build: {
      // 媒体与查询都是同步调用，不需要额外的 chunk 拆分包
      assetsInlineLimit: 4096,
    },
  },
});

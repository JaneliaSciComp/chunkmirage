// The engine in a real browser (headless Chromium): `npm run e2e` in web/engine. Playwright
// starts Vite's dev server on e2e/page.html, a page with the engine alone, no viewer; the
// workers load Pyodide from its CDN, so the tests need the network. `npx playwright install
// chromium-headless-shell` fetches the browser once. Headless Chromium has JSPI but no WebGPU
// unless asked: the project "webgpu" runs the GPU tests (e2e/gpu.spec.ts) with SwiftShader, a
// WebGPU adapter in software, so shaders are checked without a GPU; "chromium" runs every test
// without WebGPU, the GPU tests on their CPU fallback.
import { defineConfig } from "@playwright/test";

const PORT = 5176;

export default defineConfig({
  testDir: "e2e",
  timeout: 120_000,  // the first view loads Pyodide and numpy
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? "github" : "list",
  use: { baseURL: `http://localhost:${PORT}` },
  projects: [
    { name: "chromium", use: { browserName: "chromium" } },
    {
      name: "webgpu",
      testMatch: "gpu.spec.ts",
      use: { browserName: "chromium", launchOptions: { args: ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"] } },
    },
  ],
  webServer: {
    command: `npx vite --config e2e/vite.config.ts --port ${PORT} --strictPort`,
    url: `http://localhost:${PORT}/page.html`,
    reuseExistingServer: !process.env.CI,
  },
});

import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 대시보드 탭에 넣지 않고 주소로 바로 들어가는 화면들. 번들 진입점은 index.html 과 recog.html 둘뿐이다:
//   /recog.html      부품 인식(라이브). 번들
//   /mAP_Test.html   공인시험 채점. public/ 의 단독 html 이 그대로 복사된다
//   /gt_label.html   GT 만들기. 위와 같다
// 단독 html 이던 시절의 주소를 그대로 유지한다(문서·심사 자료에 이 주소가 적혀 있다).
// 부품 인식의 옛 단독 파일은 동결 사본으로 남긴다(public/legacy/recog.html -> /legacy/recog.html).
import { resolve } from 'path'

export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    rollupOptions: {
      input: {
        index: resolve(__dirname, 'index.html'),
        recog: resolve(__dirname, 'recog.html'),
      },
    },
  },
  // API 대상. 기본은 로컬 7862. 토르 API 에 화면을 붙일 때(토르는 프론트가 없다):
  //   XR_API=http://<토르 IP>:7862 npm run dev   ->  http://localhost:5173/mAP_Test.html
  server: {
    proxy: {
      '/api': process.env.XR_API || 'http://127.0.0.1:7862',
    },
  },
})

FROM node:22-slim
COPY --from=oven/bun:1.4.5 /usr/local/bin/bun /usr/local/bin/bun
WORKDIR /usr/src/app
COPY package.json bun.lock ./
COPY scripts/ ./scripts/
COPY quartz/ ./quartz/
COPY quartz.ts quartz.config.yaml quartz.config.default.yaml tsconfig.json globals.d.ts index.d.ts ./
RUN bun install --frozen-lockfile
COPY published/ ./published/
COPY migration/ ./migration/
COPY data/ ./data/
ENV KAREEM_PUBLISHED_ONLY=1 KAREEM_PREVIEW_HOST=0.0.0.0
RUN bun run build
EXPOSE 8088
CMD ["node", "scripts/serve.mjs"]

FROM node:24.7.0-bookworm-slim AS build
WORKDIR /app/harnesses/pi
RUN npm install --global pnpm@11.25.0
COPY harnesses/pi/package.json harnesses/pi/pnpm-lock.yaml harnesses/pi/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile
COPY harnesses/pi/tsconfig.json ./
COPY harnesses/pi/src ./src
RUN pnpm run build
# Preserve pnpm's linked dependency tree. Dev tooling remains for reproducible diagnostics.
FROM node:24.7.0-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 python3-numpy qemu-system-x86 qemu-system-arm qemu-utils && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /app/harnesses/pi ./harnesses/pi
COPY tasks ./tasks
USER node
ENTRYPOINT ["node", "/app/harnesses/pi/dist/main.js"]

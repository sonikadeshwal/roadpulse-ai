FROM node:22-alpine

WORKDIR /app

COPY api-gateway/package.json ./package.json
RUN npm install --omit=dev

COPY api-gateway/tsconfig.json ./tsconfig.json
COPY api-gateway/src ./src

RUN npx nest build

EXPOSE 3000
CMD ["node", "dist/main"]

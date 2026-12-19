import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Proxy JARVIS dashboard endpoints (dashboard/server.py, port 8000)
  async rewrites() {
    const backend = process.env.JARVIS_BACKEND_URL ?? "http://127.0.0.1:8000";
    return [
      { source: "/api/:path*", destination: `${backend}/api/:path*` },
      { source: "/uploads/:path*", destination: `${backend}/uploads/:path*` },
    ];
  },
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;

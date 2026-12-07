/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
  experimental: { webpackBuildWorker: false, cpus: 2 },
  webpack(config, { isServer }) {
    if (isServer) config.externals.push("onnxruntime-node", "sharp");
    else config.resolve.alias["onnxruntime-node"] = false;
    return config;
  },
};

module.exports = nextConfig;
